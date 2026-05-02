"""
================================================================
  NANOROBOT VASCULAR SIMULATION
  Biomedical Engineering Project – University Presentation
================================================================
  Vessel geometry  : L = 60 μm,  D = 3 μm
  Stenosis         : x = 25–35 μm,  60 % area reduction (ECCENTRIC)
  Blood            : ρ = 1060 kg/m³,  μ = 0.0035 Pa·s
  Inlet velocity   : U_in = 0.20 m/s  (coronary artery range)
  Nanorobot        : d = 2 μm, PLGA coating + iron-oxide core

  KEY FEATURE: Eccentric (asymmetric) stenosis — plaque grows from
  ONE SIDE only (lower wall), matching real atherosclerosis anatomy.
================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import Normalize
from matplotlib import cm

plt.rcParams.update({'font.size': 11, 'font.family': 'DejaVu Sans'})

# ─────────────────────────────────────────────────────────────
# SECTION 1 – PHYSICAL PARAMETERS
# ─────────────────────────────────────────────────────────────
rho_bl = 1060.0      # blood density            [kg/m³]
mu_bl  = 0.0035      # blood dynamic viscosity  [Pa·s]
U_in   = 0.20        # average inlet velocity   [m/s]

L   = 60e-6          # vessel length   [m]
D   =  3e-6          # vessel diameter [m]
R   =  D / 2         # vessel radius   [m] → 1.5 μm

xs  = 20e-6          # stenosis start  [m]
xe  = 40e-6          # stenosis end    [m]
eps = 0.60           # 60% area reduction

# For an ECCENTRIC plaque on one side: the plaque protrudes inward
# from the LOWER wall (θ ≈ -π/2 direction).
# The plaque height at the throat needed to reduce area by 60%:
#   Area_clear = π R² (1 - ε) → clear radius = R√(1-ε)
#   Plaque height h = R - R√(1-ε)
h_max  = R * (1 - np.sqrt(1 - eps))   # max plaque protrusion ≈ 0.551 μm
R_eff  = R * np.sqrt(1 - eps)         # effective half-lumen at throat

# Nanorobot
d_r   = 2e-6
rho_r = 4500.0
m_r   = rho_r * (4/3) * np.pi * (d_r/2)**3
b     = 3 * np.pi * mu_bl * d_r
F_mag = 600e-10

print("─" * 58)
print("  NANOROBOT SIMULATION — ECCENTRIC STENOSIS MODEL")
print("─" * 58)
print(f"  Vessel      : L = {L*1e6:.0f} μm,  D = {D*1e6:.0f} μm")
print(f"  Stenosis    : x = {xs*1e6:.0f}–{xe*1e6:.0f} μm,  ε = {eps*100:.0f}%  (ECCENTRIC)")
print(f"  Plaque h_max: {h_max*1e6:.3f} μm  (one-sided, lower wall)")
print(f"  Blood       : ρ = {rho_bl} kg/m³,  μ = {mu_bl} Pa·s")
print(f"  U_inlet     : {U_in} m/s")
print(f"  Robot mass  : {m_r:.3e} kg")
print(f"  Drag coeff  : {b:.3e} N·s/m")
print(f"  F_magnetic  : {F_mag:.2e} N")
print("─" * 58)


# ─────────────────────────────────────────────────────────────
# SECTION 2 – ECCENTRIC GEOMETRY FUNCTIONS
# ─────────────────────────────────────────────────────────────
def plaque_height(x):
    """
    Returns the local plaque protrusion height h(x) from the lower wall.
    Uses a raised-cosine profile → smooth transition, zero outside stenosis.
    """
    x = np.asarray(x, dtype=float)
    h = np.zeros_like(x)
    m = (x >= xs) & (x <= xe)
    xi = (x[m] - xs) / (xe - xs)
    h[m] = h_max * 0.5 * (1 - np.cos(2 * np.pi * xi))
    return h


def wall_surface(x_arr, theta_arr):
    """
    Build the 3-D vessel wall surface with ECCENTRIC plaque.

    The outer vessel wall is always a cylinder of radius R.
    The INNER lumen boundary is deformed by the plaque:
      - On the lower half (sin θ < 0): plaque pushes wall inward by h(x)·|sin θ|^k
        (k=1.5 gives a smooth, realistic lobe shape)
      - On the upper half: no plaque → lumen stays at R

    Returns (X, Y, Z) meshgrid arrays in μm.
    """
    Xm, Thm = np.meshgrid(x_arr, theta_arr)
    h = plaque_height(x_arr)           # (Nx,)

    # Plaque lobe: only protrudes where sin θ < 0 (lower side)
    sin_th = np.sin(Thm)
    lobe   = np.where(sin_th < 0, np.abs(sin_th)**1.5, 0.0)

    # Local radius = R minus plaque intrusion
    R_local = R - h[np.newaxis, :] * lobe    # (Nth, Nx)

    Ym = R_local * np.cos(Thm)
    Zm = R_local * np.sin(Thm)

    return Xm * 1e6, Ym * 1e6, Zm * 1e6


def effective_radius(x):
    """Minimum free lumen half-width at position x (upper side stays = R)."""
    return np.asarray(R - plaque_height(np.asarray(x)), dtype=float)


def u_avg_local(x):
    """
    Average velocity from continuity: U(x) = U_in · (R / r_eff(x))²
    """
    return U_in * (R / effective_radius(x))**2


def compute_wss(x):
    """
    Poiseuille WSS: τ_w = 4μU_avg / r_eff
    Post-stenosis recirculation → low WSS ≈ 0.4 Pa (plaque-risk zone).
    """
    x   = np.asarray(x, dtype=float)
    r   = effective_radius(x)
    U   = u_avg_local(x)
    tau = 4 * mu_bl * U / r

    # Recirculation zone (low shear → plaque-prone)
    post = (x > xe) & (x < xe + 5e-6)
    tau[post] *= 0.08

    return tau


# ─────────────────────────────────────────────────────────────
# SECTION 3 – NANOROBOT DYNAMICS
# ─────────────────────────────────────────────────────────────
def simulate_nanorobot():
    """
    Quasi-static Stokes regime:
        v_robot = v_fluid + F_magnetic / b
    Magnetic force guides robot from centreline toward plaque target
    on the LOWER wall (eccentric plaque position).
    """
    dt     = 1e-8
    t_end  = 30e-4
    n_step = int(t_end / dt)

    # Target: mid-stenosis, near lower wall (where plaque is)
    target = np.array([30e-6, -R * 0.65])

    pos  = np.array([0.5e-6, 0.0])   # start at inlet, centreline

    record_every = 30
    traj = [pos.copy()]

    for step in range(n_step):
        x, y = pos

        r_eff = effective_radius(np.array([float(x)]))[0]
        Uav   = u_avg_local(np.array([float(x)]))[0]

        # Parabolic velocity profile (simplified, uses effective radius)
        ry  = min(abs(y), r_eff * 0.999)
        u_f = 2 * Uav * (1 - (ry / r_eff)**2)
        v_fluid = np.array([u_f, 0.0])
        if x < 10e-6:
            f_scale = 0
        elif x < 25e-6:
            f_scale = (x - 10e-6) / (15e-6)  # يزداد من 0 إلى 1 تدريجياً
        else:
            f_scale = 1.0
        # Magnetic force toward plaque target
        delta = target - pos
        dist  = np.linalg.norm(delta) + 1e-18
        F_m   = (F_mag * f_scale) * delta / dist

        # Terminal velocity
        v_robot = v_fluid + F_m / b
        pos     = pos + v_robot * dt

        # Wall boundary (simplified: use R as outer bound)
        if abs(pos[1]) >= R * 0.97:
            pos[1] = np.sign(pos[1]) * R * 0.96

        if step % record_every == 0:
            traj.append(pos.copy())

        if pos[0] >= L:
            traj.append(pos.copy())
            print(f"  ✓ Robot reached outlet at t = {step*dt*1e6:.1f} μs")
            break

        if pos[0] >= 30e-6:
            pos[0] = 30e-6 
            pos[1] = -R + plaque_height(np.array([30e-6]))[0]
            traj.append(pos.copy())
            print(f"  ✓ Robot reached peak target at x = 30 μm")
            break

    return np.array(traj)


traj = simulate_nanorobot()
print(f"  Trajectory: {len(traj)} recorded points")


# ─────────────────────────────────────────────────────────────
# SECTION 4 – FIGURE 1: 3-D VESSEL + WSS  (ECCENTRIC PLAQUE)
# ─────────────────────────────────────────────────────────────
print("\n  Rendering Figure 1: 3-D WSS map (eccentric stenosis) …")

Nx     = 400
Nth    = 180           # more resolution for smooth plaque lobe
x_arr  = np.linspace(0, L, Nx)
th_arr = np.linspace(0, 2 * np.pi, Nth)

Xm, Ym, Zm = wall_surface(x_arr, th_arr)

# WSS mapped onto the surface — vary by circumferential angle too
# (plaque side has low WSS, opposite side has high WSS at throat)
WSS_base = compute_wss(x_arr)          # (Nx,)
WSS_mesh = np.tile(WSS_base, (Nth, 1)) # (Nth, Nx)

# Modulate WSS by circumferential position:
# Lower side (sin θ < 0) → lower WSS at stenosis (plaque zone)
sin_th   = np.sin(np.meshgrid(x_arr, th_arr)[1])
# At stenosis region, lower side gets damped further
in_sten  = (Xm >= xs*1e6) & (Xm <= xe*1e6)
lower    = sin_th < 0
WSS_mesh = np.where(in_sten & lower, WSS_mesh * 0.25, WSS_mesh)

vmin, vmax = WSS_mesh.min(), WSS_mesh.max()
norm        = Normalize(vmin=vmin, vmax=vmax)
face_colors = cm.jet(norm(WSS_mesh))

fig1 = plt.figure(figsize=(16, 8), facecolor='#EAEEF2')
ax3d = fig1.add_subplot(111, projection='3d', facecolor='#EAEEF2')

ax3d.plot_surface(Xm, Ym, Zm,
                  facecolors=face_colors,
                  linewidth=0, antialiased=True,
                  alpha=0.97, shade=False)

# ── Semi-transparent outer vessel cylinder for realism ──
th2 = np.linspace(0, 2*np.pi, 80)
x2  = np.linspace(0, L*1e6, 60)
X2, Th2 = np.meshgrid(x2, th2)
Y2 = R*1e6 * np.cos(Th2)
Z2 = R*1e6 * np.sin(Th2)
ax3d.plot_surface(X2, Y2, Z2,
                  color="#F74545", alpha=0.08,
                  linewidth=0, shade=False)

# ── Colorbar ──
sm = plt.cm.ScalarMappable(cmap='jet', norm=norm)
sm.set_array([])
cbar = fig1.colorbar(sm, ax=ax3d, shrink=0.42, pad=0.07,
                     aspect=16, orientation='vertical')
cbar.set_label('Wall Shear Stress  [Pa]', fontsize=10, labelpad=8)
cbar.ax.text(3.0,  1.03, 'High', transform=cbar.ax.transAxes,
             fontsize=9, fontweight='bold', color='darkred')
cbar.ax.text(3.0, -0.05, 'Low',  transform=cbar.ax.transAxes,
             fontsize=9, fontweight='bold', color="#7A1D00")
ticks = np.linspace(vmin, vmax, 7)
cbar.set_ticks(ticks)
cbar.set_ticklabels([f'{v:.1f}' for v in ticks])

# ── Annotations ──
ax3d.text(0,   0,  R*1e6*1.6, 'Inlet',  color='k', fontsize=10, fontweight='bold')
ax3d.text(54,  0,  R*1e6*1.6, 'Outlet', color='k', fontsize=10, fontweight='bold')
ax3d.text(36,  0, -R*1e6*1.5,
          '← Low WSS / Plaque side\n   (recirculation ≈ 0.4 Pa)',
          color='navy', fontsize=8, fontstyle='italic')
ax3d.text(28,  0,  R*1e6*1.5,
          'High WSS\n(opposite wall)',
          color='darkred', fontsize=8, fontstyle='italic')

# Arrow pointing to plaque lobe
ax3d.quiver(30, 0, -R*1e6*0.6,
            0, 0, -0.3,
            color='saddlebrown', linewidth=2, arrow_length_ratio=0.4)
ax3d.text(30, 0.2, -R*1e6*1.1,
          'Eccentric\nPlaque', color='saddlebrown', fontsize=8, fontweight='bold')

ax3d.set_xlabel('X  [μm]', fontsize=9, labelpad=6)
ax3d.set_ylabel('Y  [μm]', fontsize=9, labelpad=6)
ax3d.set_zlabel('Z  [μm]', fontsize=9, labelpad=6)
ax3d.set_title(
    '3-D Wall Shear Stress — Eccentric Stenosed Vessel\n'
    'D = 3 μm  |  60% area stenosis (one-sided plaque, x = 20–40 μm)  |  U_in = 0.20 m/s',
    fontsize=11, fontweight='bold', pad=12)

ax3d.view_init(elev=22, azim=-50)
ax3d.tick_params(labelsize=8)

plt.tight_layout()
plt.savefig('/home/omobeida/yu/vessel_wss_3d_eccentric.png',
            dpi=180, bbox_inches='tight', facecolor='#EAEEF2')
#plt.show()
print("  Saved: vessel_wss_3d_eccentric.png")


# ─────────────────────────────────────────────────────────────
# SECTION 5 – FIGURE 2: NANOROBOT TRAJECTORY (2-D)
# Shows asymmetric vessel cross-section with one-sided plaque
# ─────────────────────────────────────────────────────────────
print("  Rendering Figure 2: Nanorobot trajectory …")

fig2, ax = plt.subplots(figsize=(14, 5.5), facecolor='white')
ax.set_facecolor('#FAFBFC')

xp  = np.linspace(0, L*1e6, 800)
rp  = effective_radius(xp*1e-6) * 1e6        # lumen "upper" boundary
hp  = plaque_height(xp*1e-6) * 1e6           # plaque height from lower wall

upper_wall =  R*1e6   # vessel outer radius (constant)
lower_wall = -R*1e6

# Vessel outer walls
ax.fill_between(xp,  upper_wall,  upper_wall*1.12, color='#CC2222', alpha=0.75)  # wall tissue
ax.fill_between(xp,  lower_wall*1.12, lower_wall, color='#CC2222', alpha=0.75)

# Blood lumen (inner fill)
# Upper boundary = R (constant, clean wall)
# Lower boundary = -R + plaque_height  (plaque intrudes from below)
lumen_lower = -upper_wall + hp
ax.fill_between(xp, lumen_lower, upper_wall, color='#D6EAFF', alpha=0.7, label='Blood lumen')

# Plaque (yellow-orange like real atherosclerosis)
ax.fill_between(xp, lower_wall, lumen_lower,
                color='#E8A020', alpha=0.88, label='Atherosclerotic plaque')

# Outer wall lines
ax.plot(xp,  np.full_like(xp,  upper_wall), color='#8B0000', lw=2.5)
ax.plot(xp,  np.full_like(xp,  lower_wall), color='#8B0000', lw=2.5)
ax.axhline(0, color='#AAAAAA', lw=1.0, ls='--', label='Centreline')

# Stenosis zone marker
ax.axvspan(20, 40, color='none', lw=2, edgecolor='saddlebrown',
           linestyle=':', alpha=1, label='_nolegend_')
ax.text(30, upper_wall*0.85,
        'x = 20–40 μm\n60% stenosis',
        fontsize=7.5, color='saddlebrown', ha='center',
        bbox=dict(boxstyle='round,pad=0.25', fc='wheat', alpha=0.85))

# ── Nanorobot trajectory ──
tx = traj[:, 0] * 1e6
ty = traj[:, 1] * 1e6

ax.plot(tx, ty, '-', color='royalblue', lw=3.2,
        label='Nanorobot trajectory', zorder=5)
ax.plot(tx[0],  ty[0],  'o', color='limegreen', ms=12, zorder=7,
        label='Start (inlet, centreline)',
        markeredgecolor='darkgreen', markeredgewidth=1.8)
ax.plot(tx[-1], ty[-1], '*', color='red', ms=18, zorder=7,
        label='Final position (near plaque)',
        markeredgecolor='darkred', markeredgewidth=1.2)

# Direction arrows
n_arrows = 7
step_a = max(1, len(tx) // (n_arrows + 2))
for i in range(step_a, len(tx) - step_a, step_a):
    ax.annotate('', xy=(tx[i], ty[i]),
                xytext=(tx[i-step_a], ty[i-step_a]),
                arrowprops=dict(arrowstyle='->', color='royalblue', lw=1.8))

# Low WSS annotation
ax.annotate('Low WSS region\n→ drug release triggered',
            xy=(40, -1.5), xytext=(45, -0.5),
            fontsize=8.5, color='navy', fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='navy', lw=1.4),
            bbox=dict(boxstyle='round,pad=0.3', fc='lightyellow', alpha=0.9))

# Magnetic force label
ax.annotate('Magnetic guidance\n($F_{mag}$ = 0.06 nN)',
            xy=(tx[len(tx)//2], ty[len(tx)//2]),
            xytext=(12, 0.9),
            fontsize=8.5, color='purple',
            arrowprops=dict(arrowstyle='->', color='purple', lw=1.2),
            bbox=dict(boxstyle='round,pad=0.3', fc='#F0E6FF', alpha=0.88))

ax.set_xlabel('Axial Position X  [μm]', fontsize=12)
ax.set_ylabel('Lateral Position Y  [μm]', fontsize=12)
ax.set_title(
    'Nanorobot Navigation — Eccentric Atherosclerotic Plaque\n'
    r"Newton's 2nd Law  |  Stokes Drag + External Magnetic Force",
    fontsize=12, fontweight='bold', pad=10)
ax.legend(fontsize=9, loc='upper right', framealpha=0.93,
          edgecolor='gray', fancybox=True)
ax.set_xlim(-1, 63)
ax.set_ylim(-R*1e6*1.35, R*1e6*1.35)
ax.grid(True, alpha=0.20, ls=':', color='gray')
plt.tight_layout()
plt.savefig('/home/omobeida/yu/nanorobot_trajectory_eccentric.png',
            dpi=180, bbox_inches='tight', facecolor='white')
print("  Saved: nanorobot_trajectory_eccentric.png")


# ─────────────────────────────────────────────────────────────
# SECTION 6 – FIGURE 3: HEMODYNAMIC PROFILES
# ─────────────────────────────────────────────────────────────
print("  Rendering Figure 3: Hemodynamic profiles …")

x_p   = np.linspace(0, L, 800)
wss_p = compute_wss(x_p)
u_p   = u_avg_local(x_p)

fig3, (ax_v, ax_w) = plt.subplots(2, 1, figsize=(13, 8),
                                   sharex=True, facecolor='white')
fig3.suptitle('Hemodynamic Profiles — Eccentric Stenosed Vessel',
              fontsize=13, fontweight='bold', y=0.98)

ax_v.plot(x_p*1e6, u_p, color='royalblue', lw=2.8, label='U_avg(x)')
ax_v.axhline(U_in, color='gray', ls='--', lw=1.5,
             label=f'Inlet velocity = {U_in} m/s')
ax_v.axvspan(20, 40, color='#E8A020', alpha=0.25, label='Stenosis (plaque) region')
ax_v.fill_between(x_p*1e6, 0, u_p, alpha=0.12, color='royalblue')
ax_v.annotate(f'U_max ≈ {u_p.max():.2f} m/s',
              xy=(30, u_p.max()), xytext=(40, u_p.max()*0.9),
              fontsize=9, color='royalblue',
              arrowprops=dict(arrowstyle='->', color='royalblue'))
ax_v.set_ylabel('Average Velocity  [m/s]', fontsize=11)
ax_v.legend(fontsize=9)
ax_v.grid(True, alpha=0.25)
ax_v.set_facecolor('#FAFAFA')

ax_w.plot(x_p*1e6, wss_p, color='crimson', lw=2.8, label='WSS τ_w(x)')
ax_w.axhline(0.4, color='navy', ls='--', lw=1.8,
             label='Plaque-risk threshold ≈ 0.4 Pa')
ax_w.axvspan(20, 40, color='#E8A020', alpha=0.25, label='Stenosis region')
ax_w.fill_between(x_p*1e6, 0, wss_p, alpha=0.12, color='crimson')
ax_w.annotate('Post-stenosis recirculation\n(low WSS → drug release)',
              xy=(37, 0.4), xytext=(44, wss_p.max()*0.35),
              fontsize=8.5, color='navy',
              arrowprops=dict(arrowstyle='->', color='navy'))
ax_w.set_xlabel('Axial Position X  [μm]', fontsize=11)
ax_w.set_ylabel('Wall Shear Stress  [Pa]', fontsize=11)
ax_w.legend(fontsize=9)
ax_w.grid(True, alpha=0.25)
ax_w.set_facecolor('#FAFAFA')

plt.tight_layout()
plt.savefig('/home/omobeida/yu/hemodynamic_profiles_eccentric.png',
            dpi=180, bbox_inches='tight', facecolor='white')
print("  Saved: hemodynamic_profiles_eccentric.png")

print("\n  ✅  All figures saved successfully.")
