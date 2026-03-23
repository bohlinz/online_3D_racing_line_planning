import os
import sys
import yaml
import numpy as np
import casadi as ca
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle


params = {
    'track_name': 'LVMS_3d_smoothed.csv',
    'optimization_horizon': 500.0,  # in meter
    # 'track_name': 'mount_panorama_3d_smoothed.csv',
    # 'optimization_horizon': 300.0,  # in meter
    'vehicle_name': 'dallaraAV21',
    'gg_mode': 'polar',  # polar or diamond
    'gg_margin': 0.0,
    'safety_distance': 0.5,  # in meter
    'V_max': None,  # V_max in m/s (set to None for limitless)
    'V_max_after': 40.0  # apply V_max after x seconds (simulation time)
}
# next state assuming perfect tracking of the racing line and 100ms calculation time
assumed_calc_time = 0.1  # needed since the visualization is not the fastest

# paths
dir_path = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(dir_path, '..', 'data')
vehicle_params_path = os.path.join(data_path, 'vehicle_params', 'params_' + params['vehicle_name'] + '.yml')
gg_diagram_path = os.path.join(data_path, 'gg_diagrams', params['vehicle_name'], 'velocity_frame')
track_path = os.path.join(data_path, 'smoothed_track_data')
raceline_out_path = os.path.join(data_path, 'global_racing_lines')
obstacle_config_path = os.path.join(
    dir_path,
    'virtual_obstacle_config.yml',
)
sys.path.append(os.path.join(dir_path, '..', 'src'))

# load vehicle and tire parameters
with open(vehicle_params_path, 'r') as stream:
    params.update(yaml.safe_load(stream))

with open(obstacle_config_path, 'r') as stream:
    obstacle_config = yaml.safe_load(stream)

from track3D import Track3D
from ggManager import GGManager
from local_racing_line_planner import LocalRacinglinePlanner
from point_mass_model import export_point_mass_ode_model
from virtial_obstacle_handler import VirtialObstacleHandler
from visualizer import Visualizer


# create instances
track_handler = Track3D(
        path=os.path.join(track_path, params['track_name'])
    )

gg_handler = GGManager(
    gg_path=gg_diagram_path,
    gg_margin=params['gg_margin']
)

point_mass_model = export_point_mass_ode_model(
        vehicle_params=params['vehicle_params'],
        track_handler=track_handler,
        gg_handler=gg_handler,
        optimization_horizon=params['optimization_horizon'],
        gg_mode=params['gg_mode']
)

local_raceline_planner = LocalRacinglinePlanner(
    params=params,
    track_handler=track_handler,
    gg_handler=gg_handler,
    model=point_mass_model,
    optimization_horizon=params['optimization_horizon'],
    gg_mode=params['gg_mode'],
)

obstacle_handler = VirtialObstacleHandler(obstacle_config)
static_obstacles = obstacle_handler.get_static_obstacles()
dynamic_obstacle_cfg = obstacle_handler.get_dynamic_obstacle()
dynamic_obstacle_sequence = []
dynamic_obstacle_speed = 0.0

dynamic_obstacle_render = None
if dynamic_obstacle_cfg is not None:
    dynamic_obstacle_render = {
        's': float(dynamic_obstacle_cfg['s0']),
        'n': float(dynamic_obstacle_cfg['n0']),
        'half_length_s': float(dynamic_obstacle_cfg['half_length_s']),
        'half_width_n': float(dynamic_obstacle_cfg['half_width_n']),
        'safety_margin': float(dynamic_obstacle_cfg['safety_margin']),
        'pass_side': dynamic_obstacle_cfg['pass_side'],
        'is_dynamic': True,
    }
dynamic_obstacle_s = (
    float(dynamic_obstacle_cfg['s0'])
    if dynamic_obstacle_cfg is not None
    else 0.0
)


def build_dynamic_constraint_obstacles(
        dyn_sequence,
        dyn_template,
        obstacle_speed: float,
        seq_step: float = 0.1,
        sample_stride: int = 5,
):
    if dyn_template is None or not dyn_sequence:
        return []

    # Inflate s-extent so sparse samples still cover continuous motion.
    half_length_s = (
        float(dyn_template['half_length_s'])
        + 0.5 * max(0.0, float(obstacle_speed)) * seq_step * sample_stride
    )

    dyn_constraints = []
    for idx, dyn_pos in enumerate(dyn_sequence):
        if idx % sample_stride != 0 and idx != len(dyn_sequence) - 1:
            continue

        dyn_constraints.append(
            {
                's': float(dyn_pos['s']),
                'n': float(dyn_pos['n']),
                'half_length_s': half_length_s,
                'half_width_n': float(dyn_template['half_width_n']),
                'safety_margin': float(dyn_template['safety_margin']),
                'pass_side': dyn_template['pass_side'],
                'is_dynamic': True,
            }
        )

    return dyn_constraints


def get_active_obstacles(
        obstacle_s_now: float,
        track_speed_now: float,
):
    constraint_obstacles = list(static_obstacles)
    render_obstacles = list(static_obstacles)
    dyn_sequence = []
    obstacle_speed = 0.0
    if dynamic_obstacle_render is None:
        return render_obstacles, constraint_obstacles, dyn_sequence, obstacle_speed

    obstacle_speed = (
        max(0.0, float(track_speed_now))
        * float(dynamic_obstacle_cfg['factor'])
    )

    dyn_sequence = (
        obstacle_handler.get_dynamic_obstacle_time_position_sequence(
            track_speed=track_speed_now,
            current_s=obstacle_s_now,
            horizon_time=5.0,
            step_time=0.1,
            track_length=track_handler.s[-1],
        )
    )
    if dyn_sequence:
        dynamic_obstacle_render['s'] = float(dyn_sequence[0]['s'])
        dynamic_obstacle_render['n'] = float(dyn_sequence[0]['n'])
        constraint_obstacles.extend(
            build_dynamic_constraint_obstacles(
                dyn_sequence=dyn_sequence,
                dyn_template=dynamic_obstacle_render,
                obstacle_speed=obstacle_speed,
                seq_step=0.1,
                sample_stride=5,
            )
        )
    render_obstacles.append(dynamic_obstacle_render)
    return render_obstacles, constraint_obstacles, dyn_sequence, obstacle_speed


render_obstacles, constraint_obstacles, dynamic_obstacle_sequence, dynamic_obstacle_speed = (
    get_active_obstacles(
        obstacle_s_now=dynamic_obstacle_s,
        track_speed_now=0.0,
    )
)

visualizer = Visualizer(
    track_handler=track_handler,
    gg_handler=gg_handler,
    vehicle_params=params['vehicle_params'],
    threeD=False,
)
visualizer.plot_obstacles(render_obstacles, track_handler)

fig_boundary, axis_boundary = plt.subplots()
axis_boundary.set_title('Local Boundary Constraints')
axis_boundary.set_xlabel('s [m]')
axis_boundary.set_ylabel('n [m]')
axis_boundary.grid()
line_lower_n, = axis_boundary.plot([0.0], [0.0], 'k--', label='n lower bound')
line_upper_n, = axis_boundary.plot([0.0], [0.0], 'k-', label='n upper bound')
line_raceline_n, = axis_boundary.plot([0.0], [0.0], 'r', label='raceline n')

obstacle_patches = []
static_label_added = False
dynamic_label_added = False
for _obs in render_obstacles:
    _is_dynamic = bool(_obs.get('is_dynamic', False))
    _face_color = 'tab:blue' if _is_dynamic else 'orange'
    _edge_color = 'navy' if _is_dynamic else 'darkorange'
    _label = '_nolegend_'
    if _is_dynamic and not dynamic_label_added:
        _label = 'dynamic obstacle'
        dynamic_label_added = True
    if (not _is_dynamic) and (not static_label_added):
        _label = 'obstacle'
        static_label_added = True
    _rect = Rectangle(
        xy=(0.0, 0.0),
        width=2.0 * _obs['half_length_s'],
        height=2.0 * _obs['half_width_n'],
        linewidth=1.5,
        edgecolor=_edge_color,
        facecolor=_face_color,
        alpha=0.5,
        label=_label,
        zorder=3,
    )
    axis_boundary.add_patch(_rect)
    obstacle_patches.append((_obs, _rect))

axis_boundary.legend()

# simulation start state
s = 0.0
n = 0.0
V = 0.0
chi = 0.0
ax = 0.0
ay = 0.0
racing_line = None
sim_time = 0.0

while 1:
    V_max = 1e3
    if params['V_max'] is not None and sim_time > params['V_max_after']:
        V_max = params['V_max']

    render_obstacles, constraint_obstacles, dynamic_obstacle_sequence, dynamic_obstacle_speed = (
        get_active_obstacles(
            obstacle_s_now=dynamic_obstacle_s,
            track_speed_now=V,
        )
    )
    visualizer.plot_obstacles(render_obstacles, track_handler)

    racing_line = local_raceline_planner.calc_raceline(
        s=s,
        V=V,
        n=n,
        chi=chi,
        ax=ax,
        ay=ay,
        safety_distance=params['safety_distance'],
        prev_solution=racing_line,
        obstacles=constraint_obstacles,
        V_max=V_max
    )

    s_plot = np.unwrap(
        racing_line['s'],
        discont=track_handler.s[-1] / 2.0,
        period=track_handler.s[-1]
    )
    boundary = local_raceline_planner.boundary_handler.get_lateral_bounds(
        s_array=racing_line['s'],
        safety_distance=params['safety_distance'],
        vehicle_width=params['vehicle_params']['total_width'],
        obstacles=constraint_obstacles,
    )
    line_lower_n.set_xdata(s_plot)
    line_lower_n.set_ydata(boundary['lower_n'])
    line_upper_n.set_xdata(s_plot)
    line_upper_n.set_ydata(boundary['upper_n'])
    line_raceline_n.set_xdata(s_plot)
    line_raceline_n.set_ydata(racing_line['n'])
    _s_mid = 0.5 * (s_plot[0] + s_plot[-1])
    _track_len = track_handler.s[-1]
    for _obs, _rect in obstacle_patches:
        _delta = (
            (_obs['s'] - _s_mid + 0.5 * _track_len)
            % _track_len
            - 0.5 * _track_len
        )
        _obs_s = _s_mid + _delta
        _rect.set_xy((
            _obs_s - _obs['half_length_s'],
            _obs['n'] - _obs['half_width_n'],
        ))

    axis_boundary.set_xlim([s_plot[0], s_plot[-1]])
    n_min = min(
        np.min(boundary['lower_n']),
        np.min(racing_line['n'])
    )
    n_max = max(
        np.max(boundary['upper_n']),
        np.max(racing_line['n'])
    )
    n_margin = max(0.5, 0.05 * (n_max - n_min))
    axis_boundary.set_ylim([n_min - n_margin, n_max + n_margin])
    fig_boundary.canvas.draw()
    fig_boundary.canvas.flush_events()

    visualizer.update(
        s=s,
        V=V,
        n=n,
        chi=chi,
        ax=ax,
        ay=ay,
        racing_line=racing_line
    )

    # ensure monotonically increasing s vector
    s_array_unwrap = np.unwrap(
        racing_line['s'],
        discont=track_handler.s[-1] / 2.0,
        period=track_handler.s[-1]
    )
    s = np.interp(assumed_calc_time, racing_line['t'], s_array_unwrap) % track_handler.s[-1]
    n = np.interp(assumed_calc_time, racing_line['t'], racing_line['n'])
    V = np.interp(assumed_calc_time, racing_line['t'], racing_line['V'])
    chi = np.interp(assumed_calc_time, racing_line['t'], racing_line['chi'])
    ax = np.interp(assumed_calc_time, racing_line['t'], racing_line['ax'])
    ay = np.interp(assumed_calc_time, racing_line['t'], racing_line['ay'])

    dynamic_obstacle_s = (
        dynamic_obstacle_s
        + dynamic_obstacle_speed * assumed_calc_time
    ) % track_handler.s[-1]

    sim_time += assumed_calc_time

# EOF
