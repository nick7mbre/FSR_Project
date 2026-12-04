% Simula il prototipo a corpo rigido: a ogni aggiornamento il trotto determina
% gli appoggi, il controllore aggiorna i riferimenti e il MPC calcola le forze.
% Le traiettorie salvate servono al confronto tra baseline e adattivo.

%% initialization
clearvars -except adaptive_enabled_from_driver sim_time_duration_from_driver ...
    experiment_from_driver
close all; clc
addpath fcns fcns_MPC
clear fcn_FSM

%% --- parameters ---
% The final project retains one reproducible diagonal-trot gait.
gait = 0;
p = get_params(gait);
p.playSpeed = 1;
p.flag_movie = 0;     % Set to 1 only when you want the final video.

dt_sim = p.simTimeStep;
% -------------------------------------------------------------------------
% Experiment configuration
% -------------------------------------------------------------------------
% These are the only values normally changed between MATLAB experiments.
% A caller may override them with an experiment_from_driver structure, e.g.
% experiment_from_driver = struct('slope_deg',13,'speed_flat_m_s',0.80, ...
%     'speed_min_m_s',0.40,'duration_s',4);
experiment.slope_deg = 13;
% Start from a verified 4 s segment; longer trials are enabled only after
% the selected speed has passed this reproducible test.
experiment.duration_s = 4;
experiment.speed_flat_m_s = 0.80;
experiment.speed_min_m_s = 0.40;
experiment.speed_slope_limit_deg = 30;
experiment.tag = '';
experiment.show_progress = true;
% Stop a trial once the SRB has clearly lost its terrain-relative posture.
% This avoids spending solver time on an already invalid trajectory.
experiment.stop_on_fall = true;
experiment.minimum_normal_height_m = 0.10;
experiment.maximum_alignment_deg = 45;
if exist('experiment_from_driver', 'var')
    fields = fieldnames(experiment_from_driver);
    for kk = 1:numel(fields)
        experiment.(fields{kk}) = experiment_from_driver.(fields{kk});
    end
end
% The waitbar is only opened in the MATLAB desktop, never in batch mode.
show_waitbar = experiment.show_progress && usejava('desktop');

% Long enough to assess steady-speed tracking on the representative slope.
if exist('sim_time_duration_from_driver', 'var')
    SimTimeDuration = sim_time_duration_from_driver;
else
    SimTimeDuration = experiment.duration_s;
end
MAX_ITER = floor(SimTimeDuration / p.simTimeStep);

% High-level velocity command.  It is deliberately updated from the local
% touchdown-based terrain estimate below: the MATLAB controller never reads
% slope_angle or p.terrain_normal.
p.acc_d = 1;
p.speed_adaptation_enabled = false;
p.speed_flat_m_s = experiment.speed_flat_m_s;
p.speed_min_m_s = experiment.speed_min_m_s;
p.speed_slope_limit_deg = experiment.speed_slope_limit_deg;
p.vel_d = [p.speed_flat_m_s; 0];
p.yaw_d = 0;

% false = original Homework 4 baseline, true = adaptive controller.
% A driver script can set this value before executing main.m.
if exist('adaptive_enabled_from_driver', 'var')
    adaptive_enabled = adaptive_enabled_from_driver;
else
    adaptive_enabled = true;
end
% The baseline is deliberately map/terrain agnostic: it keeps its nominal
% flat-ground speed and posture.  Terrain estimates are still logged below
% only for offline evaluation, never used by its control law.
p.speed_adaptation_enabled = adaptive_enabled;
if adaptive_enabled
    run_name = 'adaptive';
else
    run_name = 'baseline';
end
if ~isempty(experiment.tag)
    run_name = sprintf('%s_%s', run_name, experiment.tag);
end

% Hidden simulation environment.  Keep this separate from p: p is passed to
% the estimator, gait and MPC, while environment is passed only to the plant.
% This makes the no-map-information constraint explicit in the MATLAB model.
environment.slope_angle = deg2rad(experiment.slope_deg);
environment.terrain_normal = [-sin(environment.slope_angle); 0; ...
    cos(environment.slope_angle)];
environment.terrain_offset = 0;

%% Model Predictive Control
% Xt = [pc dpc vR wb pf]': [30,1]
[Xt, Ut] = fcn_gen_XdUd(0, [], [1;1;1;1], p);

% Initial foot contacts are created by the environment on the ramp.
feet = reshape(Xt(19:30), [3, 4]);
feet = fcn_project_to_terrain(feet, environment.terrain_normal, ...
    environment.terrain_offset);
Xt(19:30) = feet(:);

%% logging
tstart = 0;
tend = dt_sim;
[tout, Xout, Uout, Xdout, Udout, Uext, FSMout] = deal([]);
terrainout = [];
speedout = [];
touchdown = reshape(Xt(19:30), [3, 4]);
previous_FSM = ones(4, 1);
trial_passed = true;
termination_reason = 'completed requested duration';

%% simulation
if show_waitbar
    h_waitbar = waitbar(0, 'Calculating...');
end
tic
for ii = 1:MAX_ITER
    % time vector
    t_ = dt_sim * (ii - 1) + p.Tmpc * (0:p.predHorizon - 1);

    % La macchina a stati determina la fase di ogni gamba e prepara i riferimenti
    % di stato (Xd) e di forza (Ud) sull’orizzonte di previsione.
    [FSM, Xd, Ud, Xt] = fcn_FSM(t_, Xt, p);

    % Simulator-only touchdown constraint.  When a swing leg becomes a
    % stance leg, the hidden plant places that foot on its physical terrain.
    % From this point onward the controller receives this point only through
    % Xt, exactly as it would receive a measured contact location.
    feet = reshape(Xt(19:30), [3, 4]);
    new_touchdown = previous_FSM == 2 & FSM == 1;
    if any(new_touchdown)
        feet(:, new_touchdown) = fcn_project_to_terrain( ...
            feet(:, new_touchdown), environment.terrain_normal, ...
            environment.terrain_offset);
        Xt(19:30) = feet(:);
    end
    previous_FSM = FSM;

    % Aggiorniamo le posizioni dei piedi in appoggio. Per quelli in swing teniamo
    % l’ultimo punto a terra: anche con due sole zampe in stance stimiamo un piano.
    feet = reshape(Xt(19:30), [3, 4]);
    for leg = 1:4
        if FSM(leg) == 1
            touchdown(:, leg) = feet(:, leg);
        end
    end
    [terrain_normal, terrain_pitch, terrain_roll] = ...
        fcn_estimate_terrain(touchdown);

    % Terrain-adaptive speed reference: only the estimated normal is used.
    % The hidden simulator slope remains confined to the plant model.
    if p.speed_adaptation_enabled
        estimated_slope_deg = acosd(max(-1, min(1, terrain_normal(3))));
        progress = min(estimated_slope_deg / p.speed_slope_limit_deg, 1);
        smooth_progress = progress^2 * (3 - 2 * progress);
        p.vel_d(1) = p.speed_flat_m_s - ...
            (p.speed_flat_m_s - p.speed_min_m_s) * smooth_progress;
    end

    % Adapt the body reference using only the estimated local terrain.
    if adaptive_enabled
        Xd = fcn_adapt_body_reference(Xd, terrain_normal, touchdown, p.z0);
        % Swing footholds must also be expressed with respect to the local
        % estimated plane, rather than the global z = 0 plane of Homework 4.
        Xd = fcn_adapt_footholds_to_terrain(Xd, terrain_normal, ...
            touchdown, FSM);
    end

    % Il QP cerca correzioni rispetto alle forze correnti Ut. Le prime 12 componenti
    % sono le tre correzioni per ciascuna delle quattro zampe al primo passo.
    [H, g, Aineq, bineq, Aeq, beq] = fcn_get_QP_form_eta(Xt, Ut, Xd, Ud, p);
    [zval, basic_info, adv_info] = qpSWIFT( ...
        sparse(H), g, sparse(Aeq), beq, sparse(Aineq), bineq);
    Ut = Ut + zval(1:12);

    % external disturbance
    [u_ext, p_ext] = fcn_get_disturbance(tstart, p);
    p.p_ext = p_ext;
    u_ext = 0 * u_ext;

    % The plant receives contact states and the hidden terrain geometry.
    p.FSM = FSM;

    % Integriamo la dinamica con le forze appena calcolate. L’ultimo stato di ode45
    % diventa il punto di partenza dell’aggiornamento successivo.
    [t, X] = ode45(@(t, X) dynamics_SRB_slope( ...
        t, X, Ut, Xd, 0 * u_ext, p, environment), [tstart, tend], Xt);

    % update
    Xt = X(end, :).';
    tstart = tend;
    tend = tstart + dt_sim;

    % Il primo campione coincide con la fine del passo precedente: lo saltiamo
    % per non duplicare lo stesso istante nelle traiettorie salvate.
    lent = length(t(2:end));
    tout = [tout; t(2:end)];
    Xout = [Xout; X(2:end, :)];
    Uout = [Uout; repmat(Ut.', [lent, 1])];
    Xdout = [Xdout; repmat(Xd(:, 1).', [lent, 1])];
    Udout = [Udout; repmat(Ud(:, 1).', [lent, 1])];
    Uext = [Uext; repmat(u_ext.', [lent, 1])];
    FSMout = [FSMout; repmat(FSM.', [lent, 1])];
    terrainout = [terrainout; repmat([terrain_pitch, terrain_roll, ...
        terrain_normal.'], [lent, 1])];
    speedout = [speedout; repmat(p.vel_d(1), [lent, 1])];

    % End an already fallen trial cleanly.  These quantities are used only
    % after integration, hence never influence the controller.
    current_normal_height = Xt(1:3).' * environment.terrain_normal - ...
        environment.terrain_offset;
    current_body_z_axis = Xt(13:15);
    current_alignment_deg = acosd(max(-1, min(1, ...
        current_body_z_axis.' * environment.terrain_normal)));
    if experiment.stop_on_fall && ii > 5 && ...
            (current_normal_height < experiment.minimum_normal_height_m || ...
             current_alignment_deg > experiment.maximum_alignment_deg)
        trial_passed = false;
        termination_reason = sprintf(['fall criterion at %.2f s ', ...
            '(height %.3f m, alignment %.1f deg)'], ...
            tout(end), current_normal_height, current_alignment_deg);
        fprintf('Trial stopped: %s\n', termination_reason);
        break
    end

    if show_waitbar
        waitbar(ii / MAX_ITER, h_waitbar, 'Calculating...');
    end
    if experiment.show_progress && (ii == 1 || ii == MAX_ITER || ...
            mod(ii, max(1, floor(MAX_ITER / 10))) == 0)
        fprintf('MPC progress: %3.0f %%\n', 100 * ii / MAX_ITER);
    end
end
if show_waitbar
    close(h_waitbar)
end
fprintf('Calculation Complete!\n')
toc

%% save this run for the baseline/adaptive comparison
if ~isfolder('results')
    mkdir results
end
% The true slope is saved only as offline evaluation metadata.
slope_angle = environment.slope_angle;
% Offline evaluation only: all quantities below are derived after the run.
% The controller never receives slope_angle or terrain_normal from environment.
tangent = [cos(slope_angle); 0; sin(slope_angle)];
tangent_speed = Xout(:, 4:6) * tangent;
normal_height = Xout(:, 1:3) * environment.terrain_normal - ...
    environment.terrain_offset;
body_z_axis = Xout(:, 13:15);
alignment_deg = acosd(max(-1, min(1, ...
    body_z_axis * environment.terrain_normal)));
last_second = tout >= tout(end) - min(1, tout(end));
summary = struct( ...
    'trial_passed', trial_passed, ...
    'termination_reason', termination_reason, ...
    'duration_s', tout(end), ...
    'slope_deg', rad2deg(slope_angle), ...
    'forward_displacement_m', Xout(end, 1) - Xout(1, 1), ...
    'final_tangent_speed_m_s', tangent_speed(end), ...
    'mean_last_second_tangent_speed_m_s', mean(tangent_speed(last_second)), ...
    'maximum_tangent_speed_m_s', max(tangent_speed), ...
    'mean_last_second_reference_m_s', mean(speedout(last_second)), ...
    'mean_last_second_normal_height_m', mean(normal_height(last_second)), ...
    'mean_last_second_alignment_deg', mean(alignment_deg(last_second)), ...
    'maximum_alignment_deg', max(alignment_deg));
fprintf(['%s | slope %.1f deg | mean speed last second %.3f m/s | ', ...
    'mean reference %.3f m/s\n'], run_name, summary.slope_deg, ...
    summary.mean_last_second_tangent_speed_m_s, ...
    summary.mean_last_second_reference_m_s);
save(fullfile('results', [run_name '.mat']), 'tout', 'Xout', 'Uout', ...
    'Xdout', 'Udout', 'Uext', 'FSMout', 'terrainout', 'speedout', ...
    'slope_angle', 'environment', 'experiment', 'summary');
writetable(struct2table(summary), ...
    fullfile('results', [run_name '_summary.csv']));
p.movie_name = run_name;

%% Animation
if p.flag_movie
    p_visual = p;
    p_visual.terrain_normal = environment.terrain_normal;
    p_visual.terrain_offset = environment.terrain_offset;
    [t, EA, EAd] = fig_animate(tout, Xout, Uout, Xdout, Udout, Uext, p_visual);
end
