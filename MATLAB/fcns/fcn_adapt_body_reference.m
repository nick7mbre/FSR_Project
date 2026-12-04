function Xd = fcn_adapt_body_reference(Xd, normal, touchdown, body_height)
% Adapt body orientation and height to the estimated terrain plane.

if nargin < 4
    body_height = 0.20;
end

% Keep the commanded heading, but make the body z-axis parallel to the
% estimated terrain normal.
R0 = reshape(Xd(7:15, 1), [3, 3]);
heading = atan2(R0(2, 1), R0(1, 1));
x_axis = [cos(heading); sin(heading); 0];
x_axis = x_axis - normal * (normal.' * x_axis);
x_axis = x_axis / norm(x_axis);
y_axis = cross(normal, x_axis);
R_adaptive = [x_axis, y_axis, normal];

% Plane equation: normal' * point = offset.
offset = normal.' * mean(touchdown, 2);

for ii = 1:size(Xd, 2)
    x = Xd(1, ii);
    y = Xd(2, ii);
    z_plane = (offset - normal(1) * x - normal(2) * y) / normal(3);

    % Keep a constant clearance measured along the terrain normal.
    Xd(1:3, ii) = [x; y; z_plane] + body_height * normal;
    Xd(7:15, ii) = R_adaptive(:);
end
end
