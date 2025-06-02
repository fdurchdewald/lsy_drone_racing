import casadi as ca
import numpy as np
import scipy.linalg as la
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R
from lsy_drone_racing.control import Controller
from typing import Tuple


def export_quadrotor_symbols():
    """
    Liefert Symbolik + CasADi-Funktionen für einen Crazyflie-ähnlichen Quadrotor
    samt Abstand-zur-Box-Constraint.

    Returns
    -------
    x : ca.MX (14,)
        Zustandsvektor.
    u : ca.MX (4,)
        Eingangsvektor.
    p : ca.MX (6,)
        Parametervektor  [box_min(3), box_max(3)].
    f_fun : ca.Function
        Kontinuierliche Dynamik  ẋ = f(x,u).
    dist_fun : ca.Function
        Abstand des Drohnen-Schwerpunktes zur Box.  dist ≥ 0  ⇒ außerhalb / auf Oberfläche,
        dist < 0  ⇒ im Inneren der Box.
    """

    # ---------------- Konstanten ----------------
    GRAVITY = 9.806

    params_pitch_rate = [-6.003842038081178,  6.213752925707588]
    params_roll_rate  = [-3.960889336015948,  4.078293254657104]
    params_yaw_rate   = [-0.005347588299390372, 0.0]
    params_acc        = [20.907574256269616,   3.653687545690674]

    # -------------- Parameter (Box) -------------
    box_min = ca.MX.sym("box_min", 3)      # (x_min, y_min, z_min)
    box_max = ca.MX.sym("box_max", 3)      # (x_max, y_max, z_max)

    # ---------------- Zustände ------------------
    px   = ca.MX.sym("px")
    py   = ca.MX.sym("py")
    pz   = ca.MX.sym("pz")
    vx   = ca.MX.sym("vx")
    vy   = ca.MX.sym("vy")
    vz   = ca.MX.sym("vz")
    roll = ca.MX.sym("roll")
    pitch= ca.MX.sym("pitch")
    yaw  = ca.MX.sym("yaw")
    f_collective     = ca.MX.sym("f_col")
    f_collective_cmd = ca.MX.sym("f_col_cmd")
    r_cmd = ca.MX.sym("r_cmd")
    p_cmd = ca.MX.sym("p_cmd")
    y_cmd = ca.MX.sym("y_cmd")

    # ---------------- Eingänge ------------------
    df_cmd = ca.MX.sym("df_cmd")
    dr_cmd = ca.MX.sym("dr_cmd")
    dp_cmd = ca.MX.sym("dp_cmd")
    dy_cmd = ca.MX.sym("dy_cmd")

    # Vektor-Zusammenfassungen
    x = ca.vertcat(px, py, pz,
                   vx, vy, vz,
                   roll, pitch, yaw,
                   f_collective,
                   f_collective_cmd,
                   r_cmd, p_cmd, y_cmd)

    u = ca.vertcat(df_cmd, dr_cmd, dp_cmd, dy_cmd)

    # -------------- Dynamik f(x,u) --------------
    thrust = params_acc[0] * f_collective + params_acc[1]

    f_vec = ca.vertcat(
        vx,
        vy,
        vz,
        thrust * (ca.cos(roll) * ca.sin(pitch) * ca.cos(yaw) +
                  ca.sin(roll) * ca.sin(yaw)),
        thrust * (ca.cos(roll) * ca.sin(pitch) * ca.sin(yaw) -
                  ca.sin(roll) * ca.cos(yaw)),
        thrust * ca.cos(roll) * ca.cos(pitch) - GRAVITY,
        params_roll_rate[0]  * roll  + params_roll_rate[1]  * r_cmd,
        params_pitch_rate[0] * pitch + params_pitch_rate[1] * p_cmd,
        params_yaw_rate[0]   * yaw   + params_yaw_rate[1]   * y_cmd,
        10.0 * (f_collective_cmd - f_collective),
        df_cmd,
        dr_cmd,
        dp_cmd,
        dy_cmd
    )

    f_fun = ca.Function('f_fun', [x, u], [f_vec])

    # ---------- Abstand zur AABB-Box ----------
    dx = ca.fmax(ca.fmax(box_min[0] - px, px - box_max[0]), 0)
    dy = ca.fmax(ca.fmax(box_min[1] - py, py - box_max[1]), 0)
    dz = ca.fmax(ca.fmax(box_min[2] - pz, pz - box_max[2]), 0)
    dist_box = ca.sqrt(dx**2 + dy**2 + dz**2)

    p = ca.vertcat(box_min, box_max)
    dist_fun= ca.Function('dist_fun',[x, p], [dist_box])


    return x, u, p, f_fun, dist_fun


def create_ipopt_problem(Tf: float, N: int
                         ) -> Tuple[ca.Opti,
                                    dict]:          # Rückgabe-Handles
    """
    Erstellt ein CasADi/Opti-MPC (Multiple-Shooting, Vorwärts-Euler)
    mit weicher Box-Abstands-Constraint und IPOPT-Solver.

    Returns
    -------
    opti      : das Opti-Objekt (zum .solve() aufrufen)
    handles   : dict mit schnellen Zugriffen  ('X','U','S','P','xref')
    """

    # ---------- Symbolik laden ----------
    x_sym, u_sym, p_sym, f_fun, dist_fun = export_quadrotor_symbols()
    nx, nu = x_sym.size1(), u_sym.size1()

    dt = Tf / N

    # ---------- Opti-Workspace ----------
    opti = ca.Opti()

    # Entscheidungsvariablen
    X = opti.variable(nx, N+1)      # States  k=0..N
    U = opti.variable(nu, N)        # Inputs  k=0..N-1
    S = opti.variable(1,  N)        # Slack   k=0..N-1

    # Parameter (Online-Update)
    P_box = opti.parameter(6)       # box_min(3)+box_max(3)
    X_ref = opti.parameter(nx, N+1) # Tracking-Referenz pro Knoten
    X0 = opti.parameter(nx)
    opti.subject_to(X[:,0] == X0)

    handles = dict(X=X, U=U, S=S,
                P_box=P_box, X_ref=X_ref, X0=X0)  

    # ---------- Dynamik-Constraints ----------
    for k in range(N):
        xk   = X[:, k]
        uk   = U[:, k]
        f_k  = f_fun(xk, uk)
        opti.subject_to( X[:, k+1] == xk + dt * f_k )

    # ---------- Soft-Abstands-Constraint ----------
    MIN_DIST = 0.2  # [m]  analog zu lh in acados

    for k in range(N):
        dist_k = dist_fun(X[:, k], P_box)
        opti.subject_to( dist_k + S[0, k] >= MIN_DIST )
        opti.subject_to( S[0, k] >= 0 )

    # ---------- State/Input-Bounds ----------
    idx_thrust  = 9          # f_collective
    idx_th_cmd  = 10
    idx_euler_c = [11,12,13]

    opti.subject_to( X[idx_thrust, :] >= 0.1 )
    opti.subject_to( X[idx_thrust, :] <= 0.55 )
    opti.subject_to( X[idx_th_cmd, :] >= 0.1 )
    opti.subject_to( X[idx_th_cmd, :] <= 0.55 )

    for j in idx_euler_c:
        opti.subject_to( X[j, :] >= -1.57 )
        opti.subject_to( X[j, :] <=  1.57 )

    # ---------- Kostenfunktion ----------
    # Gewichtungsmatrizen (identisch zur acados-Version)
    Q = np.diag(
        [10,10,10,        # Pos
         0.01,0.01,0.01,  # Vel
         0.1,0.1,0.1,     # rpy
         0.01,0.01,       # f_col, f_col_cmd
         0.01,0.01,0.01]  # rpy_cmd
    )
    R = np.diag([0.01,0.01,0.01,0.01])

    W  = la.block_diag(Q, R)

    cost = 0

    ZERO_U = ca.MX.zeros(nu, 1)          # (4×1)

    for k in range(N):
        y   = ca.vertcat(X[:,k], U[:,k])                 # 18×1
        y_r = ca.vertcat(X_ref[:,k], ZERO_U)             # 18×1
        cost += ca.mtimes([(y - y_r).T, W, (y - y_r)])
        cost += 100 * S[0,k]**2
    # ...
    yN   = X[:,N]
    yN_r = X_ref[:,N]                    # Terminal hat keinen U-Anteil → 14×1
    cost += ca.mtimes([(yN - yN_r).T, Q, (yN - yN_r)])


    opti.minimize(cost)


    # ---------- IPOPT-Solver (RTI-Setup) ----------
    opts_ipopt = {
        "print_level": 0,
        "tol": 1e-4,                     # etwas lockerer genügt
        "max_iter": 5,                   # nur 5 Newton-Iter. → <10 ms
        "hessian_approximation": "limited-memory",
        "limited_memory_max_history": 10,
        "warm_start_init_point": "yes",  # starte mit letztem Optimum
    }
    # erste Dict gibt CasADi-Flags, zweite IPOPT-Flags
    opti.solver("ipopt", {"print_time": 0}, opts_ipopt)


    return opti, handles


def distance_to_box(px, py, pz, box_min, box_max):
    dx = np.maximum(np.maximum(box_min[0] - px, 0.0), px - box_max[0])
    dy = np.maximum(np.maximum(box_min[1] - py, 0.0), py - box_max[1])
    dz = np.maximum(np.maximum(box_min[2] - pz, 0.0), pz - box_max[2])
    return np.sqrt(dx*dx + dy*dy + dz*dz)

def build_state_vector(obs: dict[str, NDArray[np.floating]]) -> np.ndarray:
    """
    Mappt das obs-Dict auf (px,py,pz, vx,vy,vz, roll,pitch,yaw,
    f_collective, f_cmd, r_cmd,p_cmd,y_cmd).
    Felder, die nicht geliefert werden, werden neutral (=0) gesetzt.
    """
    # Pos & Vel liefert dein Env sicher
    pos = obs["pos"]
    vel = obs["vel"]

    # Quaternion → Euler (s. Abschnitt 2 unten)
    quat = obs.get("quat", np.array([0, 0, 0, 1]))
    rpy  = R.from_quat(quat).as_euler("xyz", degrees=False)

    # Aktuatorzustände initial neutral
    return np.r_[pos, vel, rpy,
                 0.3, 0.3,          # f_collective, f_cmd
                 0.0, 0.0, 0.0]     # r_cmd, p_cmd, y_cmd



class MPController(Controller):
    def __init__(self, obs, info, config):
        super().__init__(obs, info, config)

        # ---------- unverändert ----------


        self.freq = config.env.freq
        self._tick = 0
        self.gates_pos   = obs["gates_pos"]
        self.gates_quat  = obs["gates_quat"]
        self.obstacles_pos = obs["obstacles_pos"]
        waypoints = np.array(
            [
                [1.0, 1.5, 0.05],
                [0.8, 1.0, 0.2],
                [0.55, -0.3, 0.5],
                [0.2, -1.3, 0.65],
                [1.1, -0.85, 1.1],
                [0.2, 0.5, 0.65],
                [0.0, 1.2, 0.525],
                [0.0, 1.2, 1.1],
                [-0.5, 0.0, 1.1],
                [-0.5, -0.5, 1.1],
            ]
        )
        ts  = np.linspace(0, 1, waypoints.shape[0])
        csx = CubicSpline(ts, waypoints[:,0])
        csy = CubicSpline(ts, waypoints[:,1])
        csz = CubicSpline(ts, waypoints[:,2])

        des_completion_time = 8            # [s]
        ts_sim = np.linspace(0, 1, int(self.freq*des_completion_time))
        self.x_des = csx(ts_sim)
        self.y_des = csy(ts_sim)
        self.z_des = csz(ts_sim)
        self.traj_points = np.column_stack((self.x_des,
                                            self.y_des,
                                            self.z_des))

        # ---------- MPC/Opti-Parameter ----------
        self.N = 15
        self.T_HORIZON = 1.0              # [s]
        self.dt = self.T_HORIZON / self.N

        # ---------- Opti-Problem erzeugen ----------
        self.opti, h = create_ipopt_problem(self.T_HORIZON, self.N)
        self.h = h                                       # Handle-Dict merken

        # Warm-Start-Puffer (optional aber sinnvoll)
        nx, nu = 14, 4
        x0_init = build_state_vector(obs)

        self._last_X_guess = np.tile(x0_init, (self.N + 1, 1)).T   # (14, N+1)
        self._last_U_guess = np.zeros((nu, self.N))                # (4,  N)
        self.opti.set_value(self.h['X0'], x0_init)
        

        # ---------- Filter / Status ----------
        self.last_f_collective = 0.3
        self.last_rpy_cmd      = np.zeros(3)
        self.last_f_cmd        = 0.3
        self.finished = False

        self.config = config  
    


    def compute_control(self,
                        obs: dict[str, NDArray[np.floating]],
                        info: dict|None = None
                        ) -> NDArray[np.floating]:
        """
        MPC-Schritt mit CasADi/Opti + IPOPT (weiche Box-Constraint).
        Gibt [f_cmd, r_cmd, p_cmd, y_cmd] zurück.
        """
                
        # ---------- (1) Ist-Zustand berechnen ----------
        q   = obs["quat"]
        rpy = R.from_quat(q).as_euler("xyz", degrees=False)
        xcurrent = np.r_[obs["pos"],
                        obs["vel"],
                        rpy,
                        [self.last_f_collective, self.last_f_cmd],
                        self.last_rpy_cmd]

        self._last_X_guess[:, 0] = xcurrent

        # ---------- (2) Online-Parameter & Fixierung ----------
        box_min = np.array([10.0, 10.0, 0.0])
        box_max = np.array([11.0, 11.0, 1.0])

        self.opti.set_value(self.h['P_box'], np.r_[box_min, box_max])



        # ---------- (2) Zeit-Index & Trajektorien-Punkt ----------
        i = min(self._tick, len(self.x_des) - 1)
        if self._tick > i:
            self.finished = True


        # ---------- (4) Referenz-Bahn setzen ----------
        for k in range(self.N+1):
            idx = i + k
            x_ref_k = np.zeros_like(xcurrent)
            x_ref_k[0] = self.x_des[idx]
            x_ref_k[1] = self.y_des[idx]
            x_ref_k[2] = self.z_des[idx]
            x_ref_k[9] = 0.35           # f_collective_ref
            x_ref_k[10]= 0.35           # f_cmd_ref
            self.opti.set_value(self.h['X_ref'][:,k], x_ref_k)

        # ---------- (5) Warm-Start ----------
        self.opti.set_initial(self.h['X'], self._last_X_guess)
        self.opti.set_initial(self.h['U'], self._last_U_guess)
        

        # ---------- (6) Lösen ----------
        try:
            sol = self.opti.solve()
            

        except RuntimeError as e:
            print("IPOPT failed:", e)
            # Rückfall: halte vorheriges Kommando
            return np.r_[self.last_f_cmd, self.last_rpy_cmd]

        # ---------- (7) Lösung extrahieren ----------
        x1 = sol.value(self.h['X'][:,1])
        u0 = sol.value(self.h['U'][:,0])

        # ---------- (8) Filter & State-Update ----------
        w = 1 / self.config.env.freq / self.dt
        self.last_f_collective = (1 - w) * self.last_f_collective + w * x1[9]
        self.last_f_cmd        = u0[0]
        self.last_rpy_cmd      = u0[1:4]

        # Warm-Start für nächsten Zyklus speichern
        self._last_X_guess = sol.value(self.h['X'])
        self._last_U_guess = sol.value(self.h['U'])

        # ---------- (9) Rückgabe ----------
        return u0

    def step_callback(self, action, obs, reward, terminated, truncated, info) -> bool:
        """Erhöhe den Taktzähler nach jedem Environment-Step."""
        self._tick += 1
        return self.finished          # ← (falls das Gym-Wrapper ein Bool erwartet)


    def episode_callback(self):
        """Alles zurücksetzen, was zwischen Episoden persistiert."""
        self._tick = 0
        self.finished = False

        # Opti-Warm-Start zurücksetzen
        self._last_X_guess[:] = 0.0
        self._last_U_guess[:] = 0.0

        # Filterwerte zurücksetzen
        self.last_f_collective = 0.3
        self.last_f_cmd        = 0.3
        self.last_rpy_cmd[:]   = 0.0

    def get_trajectory(self) -> NDArray[np.floating]:
        """Rückgabe der Offline-Spline-Trajektorie (für Plot oder Debug)."""
        return self.traj_points





