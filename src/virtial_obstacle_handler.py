class VirtialObstacleHandler:
    """Build static and dynamic obstacle definitions for downstream modules."""

    def __init__(self, config: dict | None):
        self.config = config or {}

    @staticmethod
    def _clamp_factor(raw_factor: float) -> float:
        return max(0.0, min(1.0, float(raw_factor)))

    @staticmethod
    def _build_obstacle_shape(obstacle_cfg: dict) -> dict | None:
        length_s = float(obstacle_cfg.get('length_s', 0.0))
        width_n = float(obstacle_cfg.get('width_n', 0.0))
        if length_s <= 0.0 or width_n <= 0.0:
            return None

        return {
            'half_length_s': 0.5 * length_s,
            'half_width_n': 0.5 * width_n,
            'safety_margin': float(obstacle_cfg.get('safety_margin', 0.0)),
            'pass_side': obstacle_cfg.get('pass_side', None),
        }

    def get_static_obstacles(self):
        obstacle_cfg = self.config.get('static_obstacle', {})
        if not obstacle_cfg or not obstacle_cfg.get('enabled', False):
            return []

        obstacle_shape = self._build_obstacle_shape(obstacle_cfg)
        if obstacle_shape is None:
            return []

        return [
            {
                's': float(obstacle_cfg.get('s', 0.0)),
                'n': float(obstacle_cfg.get('n', 0.0)),
                **obstacle_shape,
            }
        ]

    def get_dynamic_obstacle(self):
        """Return dynamic obstacle definition with initial state and factor."""
        obstacle_cfg = self.config.get('dynamic_obstacle', {})
        if not obstacle_cfg or not obstacle_cfg.get('enabled', False):
            return None

        obstacle_shape = self._build_obstacle_shape(obstacle_cfg)
        if obstacle_shape is None:
            return None

        return {
            's0': float(obstacle_cfg.get('s0', 0.0)),
            'n0': float(obstacle_cfg.get('n0', 0.0)),
            'factor': self._clamp_factor(obstacle_cfg.get('factor', 0.0)),
            **obstacle_shape,
        }

    def get_dynamic_obstacle_time_position_sequence(
            self,
            track_speed: float,
            current_time: float = 0.0,
            current_s: float | None = None,
            horizon_time: float = 5.0,
            step_time: float = 0.1,
            track_length: float | None = None,
    ):
        """Build one dynamic obstacle time-position sequence for next 5 s."""
        dynamic_obstacle = self.get_dynamic_obstacle()
        if dynamic_obstacle is None:
            return []

        if horizon_time <= 0.0 or step_time <= 0.0:
            return []

        # Keep velocity non-negative and scaled by factor in [0, 1].
        obstacle_speed = (
            max(0.0, float(track_speed))
            * dynamic_obstacle['factor']
        )
        if current_s is None:
            s_start = (
                dynamic_obstacle['s0']
                + obstacle_speed * max(0.0, float(current_time))
            )
        else:
            s_start = float(current_s)

        if track_length is not None and track_length > 0.0:
            s_start = s_start % float(track_length)

        n_steps = int(round(horizon_time / step_time))
        dyn_pos_sequence = []
        for idx in range(n_steps + 1):
            t_rel = idx * step_time
            s_val = s_start + obstacle_speed * t_rel
            if track_length is not None and track_length > 0.0:
                s_val = s_val % float(track_length)

            dyn_pos_sequence.append(
                {
                    't': t_rel,
                    's': s_val,
                    'n': dynamic_obstacle['n0'],
                }
            )

        return dyn_pos_sequence


# EOF
