function Xd = fcn_adapt_footholds_to_terrain(Xd, normal, touchdown, FSM)
% Place swing-foot references relative to a locally estimated terrain plane.
% The plane is reconstructed from stance touchdown locations only.  The
% simulator's terrain geometry is intentionally not an input to this function.

normal = normal / norm(normal);
offset = normal.' * mean(touchdown, 2);

for horizon_index = 1:size(Xd, 2)
    feet_desired = reshape(Xd(19:30, horizon_index), [3, 4]);

    for leg = 1:4
        if FSM(leg) ~= 2
            % Stance feet are already stored at their physical touchdown.
            continue
        end

        x = feet_desired(1, leg);
        y = feet_desired(2, leg);
        z_plane = (offset - normal(1) * x - normal(2) * y) / normal(3);

        % fcn_FSM provides a level-ground swing clearance (approximately
        % 0--0.1 m).  Reuse that profile as a clearance above this plane.
        clearance = max(feet_desired(3, leg), -0.002);
        feet_desired(3, leg) = z_plane + clearance;
    end

    Xd(19:30, horizon_index) = feet_desired(:);
end
end
