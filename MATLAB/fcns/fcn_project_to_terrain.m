function points = fcn_project_to_terrain(points, normal, offset)
% Project 3-by-N world points onto normal' * point = offset.

for ii = 1:size(points, 2)
    points(:, ii) = points(:, ii) - normal * (normal.' * points(:, ii) - offset);
end
end
