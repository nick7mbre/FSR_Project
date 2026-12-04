function dXdt = dynamics_SRB_slope(t, Xt, Ut, Xd, U_ext, p, environment)
% Single Rigid Body dynamics with terrain known only to the environment.

mass = p.mass;
J = p.J;
g = 9.81;

pc = reshape(Xt(1:3), [3, 1]);
dpc = reshape(Xt(4:6), [3, 1]);
R = reshape(Xt(7:15), [3, 3]);
wb = reshape(Xt(16:18), [3, 1]);
pf34 = reshape(Xt(19:30), [3, 4]);
pfd34 = reshape(Xd(19:30), [3, 4]);
f34 = reshape(Ut, [3, 4]);

% Body dynamics: unchanged from the Homework 4 SRB model.
ddpc = 1 / mass * (sum(f34, 2) + U_ext) + [0; 0; -g];
dR = R * hatMap(wb);

tau_s = zeros(3, 1);
for ii = 1:4
    tau_s = tau_s + hatMap(pf34(:, ii) - pc) * f34(:, ii);
end
tau_ext = hatMap(R * p.p_ext) * U_ext;
dwb = J \ (R.' * (tau_s + tau_ext) - hatMap(wb) * J * wb);

% Foot kinematics. The environment alone applies the terrain constraint.
dpf = p.Kp_sw * (pfd34 - pf34);
for leg = 1:4
    if p.FSM(leg) == 1
        % A stance foot remains at its latest touchdown point.
        dpf(:, leg) = zeros(3, 1);
    else
        clearance = environment.terrain_normal.' * pf34(:, leg) - ...
            environment.terrain_offset;
        normal_velocity = environment.terrain_normal.' * dpf(:, leg);
        if clearance <= 1e-6 && normal_velocity < 0
            % Do not let a swing foot move below the physical ramp.
            dpf(:, leg) = dpf(:, leg) - ...
                environment.terrain_normal * normal_velocity;
        end
    end
end

dXdt = [dpc; ddpc; dR(:); dwb; dpf(:)];
end
