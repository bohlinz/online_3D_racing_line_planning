class VirtialObstacleHandler:
    """Build static obstacle definitions for boundary constraints."""

    def __init__(self, config: dict | None):
        self.config = config or {}

    def get_static_obstacles(self):
        obstacle_cfg = self.config.get('static_obstacle', {})
        if not obstacle_cfg or not obstacle_cfg.get('enabled', False):
            return []

        length_s = float(obstacle_cfg.get('length_s', 0.0))
        width_n = float(obstacle_cfg.get('width_n', 0.0))
        if length_s <= 0.0 or width_n <= 0.0:
            return []

        return [
            {
                's': float(obstacle_cfg.get('s', 0.0)),
                'n': float(obstacle_cfg.get('n', 0.0)),
                'half_length_s': 0.5 * length_s,
                'half_width_n': 0.5 * width_n,
                'safety_margin': float(obstacle_cfg.get('safety_margin', 0.0)),
                'pass_side': obstacle_cfg.get('pass_side', None),
            }
        ]


# EOF
