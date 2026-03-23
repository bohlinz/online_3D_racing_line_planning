import numpy as np


class BoundaryHandler:
    """Generate lateral bounds for planner and apply obstacle constraints."""

    def __init__(self, track_handler):
        self.track_handler = track_handler
        self.track_length = float(track_handler.s[-1])

    def get_lateral_bounds(
            self,
            s_array,
            safety_distance: float,
            vehicle_width: float,
            obstacles=None,
    ):
        s_wrapped = np.mod(s_array, self.track_length)

        w_tr_left = np.interp(
            s_wrapped,
            self.track_handler.s,
            self.track_handler.w_tr_left,
            period=self.track_length,
        )
        w_tr_right = np.interp(
            s_wrapped,
            self.track_handler.s,
            self.track_handler.w_tr_right,
            period=self.track_length,
        )

        half_vehicle_width = vehicle_width / 2.0
        lower_n = w_tr_right + half_vehicle_width + safety_distance
        upper_n = w_tr_left - half_vehicle_width - safety_distance

        if obstacles:
            lower_n, upper_n = self._apply_obstacle_constraints(
                s_wrapped=s_wrapped,
                lower_n=lower_n,
                upper_n=upper_n,
                obstacles=obstacles,
                safety_distance=safety_distance,
                half_vehicle_width=half_vehicle_width,
            )

        infeasible = lower_n > upper_n
        if np.any(infeasible):
            n_mid = 0.5 * (lower_n[infeasible] + upper_n[infeasible])
            lower_n[infeasible] = n_mid
            upper_n[infeasible] = n_mid

        return {
            'lower_n': lower_n,
            'upper_n': upper_n,
            'w_tr_left': w_tr_left,
            'w_tr_right': w_tr_right,
        }

    def _apply_obstacle_constraints(
            self,
            s_wrapped,
            lower_n,
            upper_n,
            obstacles,
            safety_distance: float,
            half_vehicle_width: float,
    ):
        lower_n = lower_n.copy()
        upper_n = upper_n.copy()

        for obstacle in obstacles:
            s_center = float(obstacle.get('s', 0.0))
            n_center = float(obstacle.get('n', 0.0))
            half_length_s = float(obstacle.get('half_length_s', 0.0))
            half_width_n = float(obstacle.get('half_width_n', 0.0))
            safety_margin = float(obstacle.get('safety_margin', 0.0))
            pass_side = obstacle.get('pass_side', None)

            if half_length_s <= 0.0:
                continue

            ds = self._wrapped_s_delta(s_wrapped, s_center)
            active_mask = np.abs(ds) <= half_length_s
            if not np.any(active_mask):
                continue

            lateral_margin = (
                safety_distance
                + half_vehicle_width
                + safety_margin
            )
            blocked_lower_n = n_center - half_width_n - lateral_margin
            blocked_upper_n = n_center + half_width_n + lateral_margin

            if pass_side == 'left':
                lower_n[active_mask] = np.maximum(
                    lower_n[active_mask],
                    blocked_upper_n,
                )
                continue

            if pass_side == 'right':
                upper_n[active_mask] = np.minimum(
                    upper_n[active_mask],
                    blocked_lower_n,
                )
                continue

            idx = np.where(active_mask)[0]
            left_space = upper_n[idx] - blocked_upper_n
            right_space = blocked_lower_n - lower_n[idx]
            pass_left = left_space >= right_space

            if np.any(pass_left):
                left_idx = idx[pass_left]
                lower_n[left_idx] = np.maximum(
                    lower_n[left_idx],
                    blocked_upper_n,
                )

            if np.any(~pass_left):
                right_idx = idx[~pass_left]
                upper_n[right_idx] = np.minimum(
                    upper_n[right_idx],
                    blocked_lower_n,
                )

        return lower_n, upper_n

    def _wrapped_s_delta(self, s_query, s_reference: float):
        return (
            (s_query - s_reference + 0.5 * self.track_length)
            % self.track_length
            - 0.5 * self.track_length
        )


# EOF
