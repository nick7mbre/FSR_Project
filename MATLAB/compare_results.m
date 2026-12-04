function riepilogo = compare_results(tipo_analisi, file_scelti, mostra_grafici)
% COMPARE_RESULTS confronta prove salvate e restituisce una tabella con le metriche.
% Con il solo primo argomento si confrontano baseline e adattivo sulla rampa a 13 gradi:
%   riepilogo = compare_results("matlab");
%
% Il primo argomento sceglie i dati:
% -"matlab" confronta due MAT della stessa prova
% -"mujoco" confronta due CSV (adattivo per primo),
% -"diagnosi" esamina un CSV.
% Il secondo sceglie la prova o i file. Con [] si usa la scelta predefinita:
% 13 gradi in MATLAB, la coppia storica in MuJoCo, il CSV più recente in diagnosi.
% Il terzo argomento vale false per ottenere solo la tabella, true per i grafici.
% Senza argomenti si apre il confronto storico MuJoCo.
%
% Esempio per confronto finale del report sul seed 42, con tutti e tre gli argomenti:
%   adattivo = "mujoco_visual_random_course_adaptive_speed_tracking_20261105_085851_077350.csv";
%   baseline = "mujoco_visual_random_course_baseline_speed_tracking_20261105_085852_548242.csv";
%   riepilogo = compare_results("mujoco", {adattivo, baseline}, true);
% La coppia di file va indicata in questo ordine. Con true si ottengono tabella e grafici.

%% Impostazioni usate quando non vengono specificati gli argomenti
% nargin e il numero di argomenti scritti quando si chiama questa funzione.
if nargin < 1
    tipo_analisi = "mujoco";
end
if nargin < 2
    file_scelti = [];
end
if nargin < 3
    mostra_grafici = true;
end

tipo_analisi = string(tipo_analisi);
if ~isscalar(tipo_analisi)
    error('Scegli un solo tipo di analisi.');
end
if tipo_analisi ~= "mujoco" && tipo_analisi ~= "matlab" && tipo_analisi ~= "diagnosi"
    error('Il tipo di analisi deve essere "mujoco", "matlab" o "diagnosi".');
end
if ~isscalar(mostra_grafici)
    error('mostra_grafici deve essere true oppure false.');
end
mostra_grafici = logical(mostra_grafici);

if mostra_grafici
    close all;
    clc;
end

% La cartella MATLAB e quella che contiene questo file.
cartella_matlab = fileparts(mfilename('fullpath'));

%% Esegui l'analisi richiesta
if tipo_analisi == "matlab"
    riepilogo = confronta_matlab(file_scelti, mostra_grafici, cartella_matlab);
elseif tipo_analisi == "mujoco"
    riepilogo = confronta_mujoco(file_scelti, mostra_grafici, cartella_matlab);
else
    riepilogo = analizza_prova(file_scelti, mostra_grafici, cartella_matlab);
end

disp(riepilogo)
end

function riepilogo = confronta_matlab(file_scelti, mostra_grafici, cartella_matlab)
% Confronto delle due simulazioni SRB/MPC salvate da main.m.
if isempty(file_scelti)
    file_scelti = "13deg_064ms_6s";
end
assert(isscalar(string(file_scelti)), 'Select one MATLAB experiment tag.');
suffisso_prova = ['_' char(file_scelti)];
cartella_risultati = fullfile(cartella_matlab, 'results');
prova_baseline = load(fullfile(cartella_risultati, ['baseline' suffisso_prova '.mat']));
prova_adattiva = load(fullfile(cartella_risultati, ['adaptive' suffisso_prova '.mat']));

assert(abs(prova_baseline.slope_angle - prova_adattiva.slope_angle) < 1e-10, ...
    'Baseline and adaptive runs must use the same hidden slope.');

dati_baseline = calcola_grandezze_matlab(prova_baseline);
dati_adattivo = calcola_grandezze_matlab(prova_adattiva);

% Ogni riga e un controllore; ogni colonna e una grandezza da confrontare.
confronto = table;
confronto.trial_passed = [prova_baseline.summary.trial_passed;
                        prova_adattiva.summary.trial_passed];
confronto.forward_displacement_m = [prova_baseline.summary.forward_displacement_m;
                                  prova_adattiva.summary.forward_displacement_m];
confronto.mean_speed_last_s_m_s = [prova_baseline.summary.mean_last_second_tangent_speed_m_s;
                                 prova_adattiva.summary.mean_last_second_tangent_speed_m_s];
confronto.mean_normal_height_m = [prova_baseline.summary.mean_last_second_normal_height_m;
                                prova_adattiva.summary.mean_last_second_normal_height_m];
confronto.mean_alignment_error_deg = [prova_baseline.summary.mean_last_second_alignment_deg;
                                    prova_adattiva.summary.mean_last_second_alignment_deg];
confronto.Properties.RowNames = {'baseline', 'adaptive'};
riepilogo = confronto;
if mostra_grafici
    figure('Name', 'MATLAB SRB: baseline vs terrain-adaptive MPC', 'Color', 'w');
    tiledlayout(4, 1, 'Padding', 'compact', 'TileSpacing', 'compact');

    nexttile;
    plot(dati_baseline.time_s, dati_baseline.tangent_speed_m_s, 'LineWidth', 1.1);
    hold on;
    plot(dati_adattivo.time_s, dati_adattivo.tangent_speed_m_s, 'LineWidth', 1.3);
    plot(dati_baseline.time_s, dati_baseline.speed_reference_m_s, '--', 'Color', [0 0.45 0.74]);
    plot(dati_adattivo.time_s, dati_adattivo.speed_reference_m_s, '--', 'Color', [0.85 0.33 0.10]);
    grid on;
    ylabel('speed along slope [m/s]');
    legend('baseline', 'adaptive', 'baseline reference', 'adaptive reference', ...
        'Location', 'best');
    title(sprintf('Hidden constant slope: %.1f deg', rad2deg(prova_adattiva.slope_angle)));

    nexttile;
    plot(dati_baseline.time_s, dati_baseline.normal_height_m, 'LineWidth', 1.1);
    hold on;
    plot(dati_adattivo.time_s, dati_adattivo.normal_height_m, 'LineWidth', 1.3);
    yline(0, '--k', 'terrain plane');
    grid on;
    ylabel('height along normal [m]');
    legend('baseline', 'adaptive', 'Location', 'best');

    nexttile;
    plot(dati_baseline.time_s, dati_baseline.alignment_deg, 'LineWidth', 1.1);
    hold on;
    plot(dati_adattivo.time_s, dati_adattivo.alignment_deg, 'LineWidth', 1.3);
    grid on;
    ylabel('body/terrain error [deg]');
    legend('baseline', 'adaptive', 'Location', 'best');

    nexttile;
    plot(dati_baseline.time_s, rad2deg(dati_baseline.estimated_pitch_rad), 'LineWidth', 1.1);
    hold on;
    plot(dati_adattivo.time_s, rad2deg(dati_adattivo.estimated_pitch_rad), 'LineWidth', 1.3);
    yline(rad2deg(prova_adattiva.slope_angle), '--k', 'hidden slope (evaluation only)');
    % Se la stima e praticamente costante, uso comunque un intervallo
    % verticale di un grado per rendere leggibile il grafico.
    pendenza_gradi = rad2deg(prova_adattiva.slope_angle);
    ylim(pendenza_gradi + [-0.5, 0.5]);
    grid on;
    xlabel('time [s]');
    ylabel('estimated pitch [deg]');
    legend('baseline estimator', 'adaptive estimator', 'Location', 'best');

    exportgraphics(gcf, fullfile(cartella_risultati, ...
        ['matlab_baseline_vs_adaptive' suffisso_prova '.png']), ...
        'Resolution', 200);
    savefig(gcf, fullfile(cartella_risultati, ...
        ['matlab_baseline_vs_adaptive' suffisso_prova '.fig']));

    writetable(rows2vars(confronto), ...
        fullfile(cartella_risultati, ...
        ['matlab_baseline_vs_adaptive_summary' suffisso_prova '.csv']));
end
end

function riepilogo = confronta_mujoco(file_scelti, mostra_grafici, cartella_matlab)
% Confronto dei CSV MuJoCo: prima adattivo, poi baseline.
if isempty(file_scelti)
    % Questa coppia appartiene alle prove precedenti. Per il confronto del report
    % la funzione di esportazione seleziona esplicitamente i due CSV finali del seed 42.
    file_scelti = {
        'mujoco_visual_random_course_adaptive_osqp_stance_fast_20261103_123606_023200.csv', ...
        'mujoco_visual_random_course_baseline_osqp_stance_fast_20261103_130108_991599.csv'};
end
nomi_file = string(file_scelti);
assert(numel(nomi_file) == 2, 'Select {adaptive CSV, baseline CSV} from the same course/seed.');
nome_csv_adattivo = nomi_file(1);
nome_csv_baseline = nomi_file(2);
cartella_mujoco = fullfile(fileparts(cartella_matlab), 'MuJoCo', 'results');
percorso_adattivo = trova_csv(nome_csv_adattivo, cartella_mujoco);
percorso_baseline = trova_csv(nome_csv_baseline, cartella_mujoco);
caso_adattivo = regexp(percorso_adattivo, 'mujoco_visual_(.*?)_adaptive_', 'tokens', 'once');
caso_baseline = regexp(percorso_baseline, 'mujoco_visual_(.*?)_baseline_', 'tokens', 'once');
nome_confronto = 'comparison';
titolo_confronto = 'MuJoCo: baseline versus terrain adaptation';
if ~isempty(caso_adattivo) && ~isempty(caso_baseline)
    assert(strcmp(caso_adattivo{1}, caso_baseline{1}), ...
        'Select logs from the same terrain scenario and slope.');
    nome_confronto = caso_adattivo{1};
    titolo_confronto = ['MuJoCo: ', strrep(nome_confronto, '_', ' ')];
end
percorso_confronto = fullfile(cartella_mujoco, ...
    ['mujoco_baseline_vs_adaptive_', nome_confronto]);

dati_adattivo = readtable(percorso_adattivo);
dati_baseline = readtable(percorso_baseline);
controlla_csv(dati_adattivo);
controlla_csv(dati_baseline);
fprintf('Adaptive CSV: %s\nBaseline CSV: %s\n', percorso_adattivo, percorso_baseline);
fprintf('Metrics describe each whole run; terrain positions can differ at the same time.\n');
fprintf('The full adaptation ablation includes different scheduled speed references.\n');

finestra_media_s = 0.25;
[dati_adattivo.speed_smooth_m_s, dati_adattivo.distance_m] = calcola_velocita_e_distanza(dati_adattivo, finestra_media_s);
[dati_baseline.speed_smooth_m_s, dati_baseline.distance_m] = calcola_velocita_e_distanza(dati_baseline, finestra_media_s);

riepilogo = [riepilogo_mujoco(dati_baseline); riepilogo_mujoco(dati_adattivo)];
riepilogo.controller = ["flat baseline"; "terrain-adaptive"];
riepilogo = movevars(riepilogo, 'controller', 'Before', 1);
if mostra_grafici
    figure('Name', 'MuJoCo: baseline versus local terrain adaptation', ...
        'Color', 'w', 'Position', [100 80 1100 850]);
    tiledlayout(5, 1, 'Padding', 'compact', 'TileSpacing', 'compact');

    nexttile;
    plot(dati_baseline.time_s, dati_baseline.distance_m, 'LineWidth', 1.2);
    hold on;
    plot(dati_adattivo.time_s, dati_adattivo.distance_m, 'LineWidth', 1.3);
    grid on;
    ylabel('forward displacement [m]');
    legend('flat baseline', 'terrain-adaptive', 'Location', 'northwest');
    title({titolo_confronto, ...
        'Same time axis; robots can be at different terrain locations'}, ...
        'Interpreter', 'none');

    nexttile;
    plot(dati_baseline.time_s, dati_baseline.speed_smooth_m_s, 'LineWidth', 1.2);
    hold on;
    plot(dati_adattivo.time_s, dati_adattivo.speed_smooth_m_s, 'LineWidth', 1.3);
    plot(dati_baseline.time_s, dati_baseline.speed_reference_m_s, '--', 'Color', [0 0.45 0.74]);
    plot(dati_adattivo.time_s, dati_adattivo.speed_reference_m_s, '--', 'Color', [0.85 0.33 0.10]);
    grid on;
    ylabel('tangent speed [m/s]');
    legend('flat baseline', 'terrain-adaptive', 'baseline reference', ...
        'adaptive reference', 'Location', 'best');

    nexttile;
    plot(dati_baseline.time_s, dati_baseline.normal_height_m, 'LineWidth', 1.2);
    hold on;
    plot(dati_adattivo.time_s, dati_adattivo.normal_height_m, 'LineWidth', 1.3);
    grid on;
    ylabel('height along local normal [m]');
    legend('flat baseline', 'terrain-adaptive', 'Location', 'best');

    nexttile;
    plot(dati_baseline.time_s, dati_baseline.normal_alignment_error_deg, 'LineWidth', 1.2);
    hold on;
    plot(dati_adattivo.time_s, dati_adattivo.normal_alignment_error_deg, 'LineWidth', 1.3);
    grid on;
    ylabel('body/local-plane error [deg]');
    legend('flat baseline', 'terrain-adaptive', 'Location', 'best');

    nexttile;
    yyaxis left;
    plot(dati_baseline.time_s, dati_baseline.yaw_deg, 'Color', [0 0.45 0.74], 'LineWidth', 1.0);
    hold on;
    plot(dati_adattivo.time_s, dati_adattivo.yaw_deg, 'Color', [0.85 0.33 0.10], 'LineWidth', 1.0);
    ylabel('yaw [deg]');
    yyaxis right;
    plot(dati_baseline.time_s, dati_baseline.base_y_m - dati_baseline.base_y_m(1), '--', ...
        'Color', [0 0.45 0.74], 'LineWidth', 1.0);
        hold on;
    plot(dati_adattivo.time_s, dati_adattivo.base_y_m - dati_adattivo.base_y_m(1), '--', ...
        'Color', [0.85 0.33 0.10], 'LineWidth', 1.0);
    ylabel('lateral drift [m]'); grid on; xlabel('time [s]');
    legend('baseline yaw', 'adaptive yaw', 'baseline drift', 'adaptive drift', ...
        'Location', 'best');

    file_png = [percorso_confronto, '.png'];
    file_fig = [percorso_confronto, '.fig'];
    exportgraphics(gcf, file_png, 'Resolution', 200);
    savefig(gcf, file_fig);

    writetable(riepilogo, [percorso_confronto, '_summary.csv']);
end
end

function riepilogo = analizza_prova(file_scelti, mostra_grafici, cartella_matlab)
% Diagnosi di un solo CSV MuJoCo e grafici dei segnali registrati.
cartella_mujoco = fullfile(fileparts(cartella_matlab), 'MuJoCo', 'results');
if isempty(file_scelti)
    elenco_file = dir(fullfile(cartella_mujoco, 'mujoco_visual_*.csv'));
    % Cerco solo i CSV delle simulazioni, escludendo i riepiloghi.
    da_tenere = true(length(elenco_file), 1);
    for file = 1:length(elenco_file)
        if endsWith(elenco_file(file).name, '_diagnostic_summary.csv')
            da_tenere(file) = false;
        end
    end
    elenco_file = elenco_file(da_tenere);
    assert(~isempty(elenco_file), 'No MuJoCo visual CSV files were found.');
    [~, indice_recente] = max([elenco_file.datenum]);
    percorso_csv = fullfile(elenco_file(indice_recente).folder, elenco_file(indice_recente).name);
else
    assert(isscalar(string(file_scelti)), 'Select one MuJoCo CSV file.');
    percorso_csv = trova_csv(file_scelti, cartella_mujoco);
end
fprintf('MuJoCo CSV: %s\n', percorso_csv);
dati = readtable(percorso_csv);
controlla_csv(dati);
passo_campionamento_s = median(diff(dati.time_s));
campioni_media = max(1, round(0.25 / passo_campionamento_s));
% La finestra di 0,25 s attenua le oscillazioni del trotto nella curva filtrata;
% la velocità istantanea resta disponibile nella colonna tangent_velocity_m_s.
dati.speed_smooth_m_s = movmean(dati.tangent_velocity_m_s, campioni_media);
dati.forward_distance_m = dati.base_x_m - dati.base_x_m(1);
dati.lateral_drift_m = dati.base_y_m - dati.base_y_m(1);

% La linea di inizio salita serve solo nei grafici. Uso la stima registrata
% dal controllore, senza leggere la geometria nascosta del simulatore.
indice_inizio_salita = find(dati.estimated_slope_deg >= 3.0, 1, 'first');
if isempty(indice_inizio_salita)
    tempo_inizio_salita = NaN;
else
    tempo_inizio_salita = dati.time_s(indice_inizio_salita);
end

indice_caduta = find(dati.normal_height_m < 0.11 | ...
    dati.normal_alignment_error_deg > 55.0, 1, 'first');
if isempty(indice_caduta)
    tempo_caduta = NaN;
else
    tempo_caduta = dati.time_s(indice_caduta);
end

ultimi_campioni = dati.time_s >= dati.time_s(end) - min(2.0, dati.time_s(end));
% Tabella riassuntiva della singola prova.
riepilogo = table;
riepilogo.duration_s = dati.time_s(end);
riepilogo.forward_distance_m = dati.forward_distance_m(end);
riepilogo.mean_speed_last_2s_m_s = mean(dati.tangent_velocity_m_s(ultimi_campioni));
riepilogo.mean_reference_last_2s_m_s = mean(dati.speed_reference_m_s(ultimi_campioni));
riepilogo.maximum_abs_yaw_deg = max(abs(dati.yaw_deg));
riepilogo.final_yaw_deg = dati.yaw_deg(end);
riepilogo.lateral_drift_m = dati.lateral_drift_m(end);
riepilogo.minimum_contacts = min(dati.contact_count);
riepilogo.estimated_slope_entry_s = tempo_inizio_salita;
riepilogo.failure_time_s = tempo_caduta;

if mostra_grafici
    figure('Name', 'MuJoCo: single-run diagnostic', 'Color', 'w');
    tiledlayout(4, 2, 'Padding', 'compact', 'TileSpacing', 'compact');

    nexttile;
    plot(dati.time_s, dati.pitch_deg, 'LineWidth', 1.0);
    hold on;
    plot(dati.time_s, -dati.estimated_slope_deg, '--', 'LineWidth', 1.1);
    segna_inizio_salita(tempo_inizio_salita);
    grid on;
    ylabel('pitch [deg]');
    legend('trunk pitch', '-estimated terrain pitch', 'Location', 'best');
    title('Posture follows the locally estimated slope');

    nexttile;
    plot(dati.time_s, dati.forward_distance_m, 'LineWidth', 1.2);
    segna_inizio_salita(tempo_inizio_salita);
    grid on;
    ylabel('forward displacement [m]');
    title('Forward progression');

    nexttile;
    plot(dati.time_s, dati.speed_smooth_m_s, 'LineWidth', 1.2);
    hold on;
    plot(dati.time_s, dati.speed_reference_m_s, '--', 'LineWidth', 1.1);
    segna_inizio_salita(tempo_inizio_salita);
    grid on;
    ylabel('speed [m/s]');
    legend('measured, 0.25 s mean', 'reference', 'Location', 'best');
    title('Longitudinal tracking');

    nexttile;
    plot(dati.time_s, dati.normal_height_m, 'LineWidth', 1.1);
    hold on;
    yline(0.11, '--r', 'fall threshold');
    segna_inizio_salita(tempo_inizio_salita);
    grid on;
    ylabel('height along normal [m]');
    title('Body height above the local plane');

    nexttile;
    plot(dati.time_s, dati.normal_alignment_error_deg, 'LineWidth', 1.1);
    hold on;
    yline(55, '--r', 'fall threshold');
    segna_inizio_salita(tempo_inizio_salita);
    grid on;
    ylabel('alignment error [deg]');
    title('Trunk/local-plane alignment');

    nexttile;
    yyaxis left
    plot(dati.time_s, dati.yaw_deg, 'LineWidth', 1.1);
    ylabel('yaw [deg]');
    yyaxis right
    plot(dati.time_s, dati.lateral_drift_m, 'LineWidth', 1.1);
    ylabel('lateral drift [m]');
    segna_inizio_salita(tempo_inizio_salita);
    grid on;
    xlabel('time [s]');
    title('Heading and lateral drift');

    nexttile;
    stairs(dati.time_s, dati.contact_count, 'LineWidth', 1.1);
    hold on;
    if ismember('commanded_stance_mask', dati.Properties.VariableNames)
        % Nel CSV ogni piede occupa un bit: FR=1, FL=2, RR=4, RL=8.
        contatti_comandati = zeros(height(dati), 1);
        for campione = 1:height(dati)
            contatti_comandati(campione) = conta_contatti(dati.commanded_stance_mask(campione));
        end
        stairs(dati.time_s, contatti_comandati, '--', 'LineWidth', 1.0);
        legend('measured contacts', 'commanded stance legs', 'Location', 'best');
    else
        legend('measured contacts', 'Location', 'best');
    end
    linea_appoggio = yline(2, ':k', 'diagonal support');
    linea_appoggio.HandleVisibility = 'off';
    ylim([0 4.5]); yticks(0:4);
    segna_inizio_salita(tempo_inizio_salita);
    grid on;
    ylabel('number of feet');
    title('Measured contact versus commanded support');

    nexttile;
    errore_velocita = dati.speed_smooth_m_s - dati.speed_reference_m_s;
    plot(dati.time_s, errore_velocita, 'LineWidth', 1.1);
    hold on;
    yline(0, '--k');
    segna_inizio_salita(tempo_inizio_salita);
    grid on;
    xlabel('time [s]');
    ylabel('measured - reference [m/s]');
    title('Forward-speed tracking error');

    [~, nome_prova] = fileparts(percorso_csv);
    sgtitle(strrep(nome_prova, '_', ' '), 'Interpreter', 'none');

    exportgraphics(gcf, fullfile(cartella_mujoco, ...
        [nome_prova '_diagnostic.png']), 'Resolution', 200);
    writetable(riepilogo, fullfile(cartella_mujoco, ...
        [nome_prova '_diagnostic_summary.csv']));

    % Per ogni gamba confronto altezza richiesta e altezza reale del piede.
    % Cosi distinguo un problema di traiettoria da uno di esecuzione.
    colonne_altezze_reali = {'actual_foot_height_fr_m', ...
        'actual_foot_height_fl_m', 'actual_foot_height_rr_m', ...
        'actual_foot_height_rl_m'};
    colonne_altezze_richieste = {'target_foot_height_fr_m', ...
        'target_foot_height_fl_m', 'target_foot_height_rr_m', ...
        'target_foot_height_rl_m'};
    if all(ismember([colonne_altezze_reali colonne_altezze_richieste], ...
            dati.Properties.VariableNames))
        figure('Name', 'MuJoCo: per-leg swing clearance', 'Color', 'w');
        tiledlayout(2, 2, 'Padding', 'compact', 'TileSpacing', 'compact');
        nomi_gambe = {'FR', 'FL', 'RR', 'RL'};
        for gamba = 1:4
            nexttile;
            % .(nome) legge la colonna della tabella con quel nome.
            altezza_reale = dati.(colonne_altezze_reali{gamba});
            altezza_richiesta = dati.(colonne_altezze_richieste{gamba});
            plot(dati.time_s, altezza_reale, ...
                'LineWidth', 1.1);
                hold on;
            plot(dati.time_s, altezza_richiesta, '--', ...
                'LineWidth', 1.0);
            yline(0, ':k');
            segna_inizio_salita(tempo_inizio_salita);
            grid on;
            xlabel('time [s]'); ylabel('height above local plane [m]');
            title(sprintf('%s: actual versus commanded foot height', ...
                nomi_gambe{gamba}));
            legend('actual foot', 'swing target', 'Location', 'best');
        end
        sgtitle('Per-leg swing-clearance diagnostic');
        exportgraphics(gcf, fullfile(cartella_mujoco, ...
            [nome_prova '_foot_clearance.png']), 'Resolution', 200);
    end

    % Confronto i momenti richiesti con quelli calcolati dalle forze della QP.
    % Se un vecchio CSV non contiene queste colonne, salto il grafico.
    colonne_forze_richieste = {'desired_force_x_n', 'desired_force_y_n', ...
        'desired_force_z_n', 'desired_moment_x_nm', 'desired_moment_y_nm', ...
        'desired_moment_z_nm'};
    colonne_forze_calcolate = {'achieved_force_x_n', 'achieved_force_y_n', ...
        'achieved_force_z_n', 'achieved_moment_x_nm', 'achieved_moment_y_nm', ...
        'achieved_moment_z_nm'};
    if all(ismember([colonne_forze_richieste colonne_forze_calcolate], ...
            dati.Properties.VariableNames))
        figure('Name', 'MuJoCo: stance-MPC wrench tracking', 'Color', 'w');
        tiledlayout(2, 1, 'Padding', 'compact', 'TileSpacing', 'compact');

        nexttile;
        plot(dati.time_s, dati.desired_moment_x_nm, '--', 'LineWidth', 1.1);
        hold on;
        plot(dati.time_s, dati.achieved_moment_x_nm, 'LineWidth', 1.1);
        plot(dati.time_s, dati.desired_moment_y_nm, '--', 'LineWidth', 1.1);
        plot(dati.time_s, dati.achieved_moment_y_nm, 'LineWidth', 1.1);
        segna_inizio_salita(tempo_inizio_salita);
        grid on;
        ylabel('moment [N m]');
        legend('desired roll M_x', 'achieved roll M_x', ...
            'desired pitch M_y', 'achieved pitch M_y', 'Location', 'best');
        title('Roll/pitch moment realised by the constrained stance QP');

        nexttile;
        plot(dati.time_s, dati.desired_moment_z_nm, '--', 'LineWidth', 1.1);
        hold on;
        plot(dati.time_s, dati.achieved_moment_z_nm, 'LineWidth', 1.1);
        segna_inizio_salita(tempo_inizio_salita);
        grid on;
        xlabel('time [s]');
        ylabel('yaw moment [N m]');
        legend('desired yaw M_z', 'achieved yaw M_z', 'Location', 'best');
        title('Yaw moment realised by the constrained stance QP');

        sgtitle('Stance-MPC desired versus achieved wrench');
        exportgraphics(gcf, fullfile(cartella_mujoco, ...
            [nome_prova '_wrench_tracking.png']), 'Resolution', 200);
    end

    % I residui e lo stato di OSQP descrivono la soluzione numerica della QP.
    % I momenti 'achieved' sono ricavati dalle forze ottimizzate:
    % non sono misure delle vere forze di contatto del simulatore.
    colonne_qp = {'qp_backend_osqp', 'qp_status_val', 'qp_primal_residual', ...
        'qp_dual_residual', 'qp_solve_time_ms', 'qp_iterations'};
    if all(ismember(colonne_qp, dati.Properties.VariableNames)) && ...
            any(dati.qp_backend_osqp == 1 & dati.qp_status_val ~= 0)
        campioni_qp = dati.qp_backend_osqp == 1 & dati.qp_status_val ~= 0;
        figure('Name', 'MuJoCo: OSQP numerical diagnostics', 'Color', 'w');
        tiledlayout(2, 2, 'Padding', 'compact', 'TileSpacing', 'compact');
        nexttile;
        semilogy(dati.time_s(campioni_qp), max(dati.qp_primal_residual(campioni_qp), eps));
        hold on;
        semilogy(dati.time_s(campioni_qp), max(dati.qp_dual_residual(campioni_qp), eps));
        grid on;
        xlabel('time [s]');
        ylabel('solver residual');
        legend('primal', 'dual', 'Location', 'best'); title('Numerical residuals');
        nexttile;
        plot(dati.time_s(campioni_qp), dati.qp_solve_time_ms(campioni_qp));
        grid on;
        xlabel('time [s]');
        ylabel('solve time [ms]');
        title('QP assembly and solution time');
        nexttile;
        stairs(dati.time_s(campioni_qp), dati.qp_iterations(campioni_qp));
        grid on;
        xlabel('time [s]');
        ylabel('iterations'); title('OSQP iterations');
        nexttile;
        stairs(dati.time_s(campioni_qp), dati.qp_status_val(campioni_qp));
        grid on;
        xlabel('time [s]');
        ylabel('status code'); title('1 = solved');
        sgtitle('OSQP: numerical convergence, not physical tracking');
        exportgraphics(gcf, fullfile(cartella_mujoco, ...
            [nome_prova '_qp_diagnostic.png']), 'Resolution', 200);
        fprintf('OSQP solved samples: %d/%d | mean solve time: %.3f ms\n', ...
            sum(dati.qp_status_val(campioni_qp) == 1), sum(campioni_qp), ...
            mean(dati.qp_solve_time_ms(campioni_qp)));
    end
end
end

function grandezze = calcola_grandezze_matlab(prova)
% Ricavo velocita, altezza e allineamento dagli stati del modello SRB.
normale = prova.environment.terrain_normal;
tangente = [cos(prova.slope_angle); 0; sin(prova.slope_angle)];
grandezze.time_s = prova.tout;
grandezze.tangent_speed_m_s = prova.Xout(:, 4:6) * tangente;
grandezze.speed_reference_m_s = prova.speedout;
grandezze.normal_height_m = prova.Xout(:, 1:3) * normale - ...
    prova.environment.terrain_offset;
asse_z_tronco = prova.Xout(:, 13:15);
grandezze.alignment_deg = acosd(max(-1, min(1, asse_z_tronco * normale)));
grandezze.estimated_pitch_rad = prova.terrainout(:, 1);
end

function percorso_csv = trova_csv(nome_file, cartella_risultati)
% Accetto sia il percorso completo sia il solo nome del file.
nome_file = char(nome_file);
if isfile(nome_file)
    percorso_csv = nome_file;
else
    percorso_csv = fullfile(cartella_risultati, nome_file);
end
assert(isfile(percorso_csv), 'MuJoCo CSV not found: %s', percorso_csv);
end

function [velocita_filtrata, distanza] = calcola_velocita_e_distanza(dati, finestra_s)
% Filtro la velocita con una media mobile e calcolo lo spostamento.
passo_campionamento_s = median(diff(dati.time_s));
campioni_media = max(1, round(finestra_s / passo_campionamento_s));
velocita_filtrata = movmean(dati.tangent_velocity_m_s, campioni_media);
distanza = dati.base_x_m - dati.base_x_m(1);
end

function riga = riepilogo_mujoco(dati)
% Una riga del confronto: medie finali e valori estremi.
ultimi_campioni = dati.time_s >= dati.time_s(end) - 2.0;
riga = table;
riga.duration_s = dati.time_s(end);
riga.forward_distance_m = dati.base_x_m(end) - dati.base_x_m(1);
riga.mean_speed_last_2s_m_s = mean(dati.tangent_velocity_m_s(ultimi_campioni));
riga.mean_height_last_2s_m = mean(dati.normal_height_m(ultimi_campioni));
riga.mean_alignment_last_2s_deg = mean(dati.normal_alignment_error_deg(ultimi_campioni));
riga.final_yaw_deg = dati.yaw_deg(end);
riga.lateral_drift_m = dati.base_y_m(end) - dati.base_y_m(1);
riga.maximum_absolute_yaw_deg = max(abs(dati.yaw_deg));
riga.minimum_normal_height_m = min(dati.normal_height_m);
riga.maximum_alignment_error_deg = max(dati.normal_alignment_error_deg);
end

function segna_inizio_salita(tempo_s)
% Linea verticale nel grafico, esclusa dalla legenda.
if ~isnan(tempo_s)
    linea_inizio = xline(tempo_s, ':k');
    linea_inizio.HandleVisibility = 'off';
end
end

function numero_contatti = conta_contatti(maschera)
% Conto quanti dei quattro piedi sono indicati nella maschera del CSV.
maschera = uint8(maschera);
numero_contatti = 0;
for piede = 1:4
    if bitget(maschera, piede) == 1
        numero_contatti = numero_contatti + 1;
    end
end
end

function controlla_csv(dati)
% Verifico colonne necessarie, ordine dei tempi e assenza di NaN o Inf.
colonne_obbligatorie = {'time_s', 'pitch_deg', 'tangent_velocity_m_s', ...
    'normal_height_m', 'estimated_slope_deg', 'normal_alignment_error_deg', ...
    'contact_count', 'base_x_m', 'base_y_m', 'yaw_deg', 'speed_reference_m_s'};
assert(all(ismember(colonne_obbligatorie, dati.Properties.VariableNames)), ...
    'MuJoCo CSV has an unexpected format. Select a raw simulator log.');
assert(height(dati) >= 2 && all(diff(dati.time_s) > 0), ...
    'MuJoCo logs must contain increasing time samples.');
assert(all(isfinite(dati{:, colonne_obbligatorie}), 'all'), ...
    'MuJoCo CSV contains non-finite required measurements.');
end
