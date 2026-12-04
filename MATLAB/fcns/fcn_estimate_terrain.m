function [normal, pitch, roll] = fcn_estimate_terrain(touchdown)
% Estimate the local terrain plane from the last four touchdown points.

center = mean(touchdown, 2);
[~, ~, V] = svd((touchdown - center).', 'econ');
normal = V(:, end);

% The normal must point upward.
if normal(3) < 0
    normal = -normal;
end
normal = normal / norm(normal);

% Slope angles in the world frame.
pitch = atan2(-normal(1), normal(3));
roll = atan2(normal(2), normal(3));
end
