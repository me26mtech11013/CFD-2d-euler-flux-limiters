clear; clc; close all;
% =====================================================================
%  2D ISENTROPIC VORTEX: (minmod, VanLeer, MC, SuperBee) + Rusanov
%  + SSP-RK2, with limiter comparison AND grid-convergence study
%  + DEVIATION / DIFFUSION / DISPERSION error analysis
%
%  NUMERICAL METHOD: flux-limited finite-volume scheme (no slopes, no
%  reconstruction): face flux = Rusanov + phi(r)*(central - Rusanov),
%  with the limiter phi(r) = minmod / VanLeer / MC / SuperBee acting on the
%  flux.  Details are in the comment above compute_rhs.  Time stepping is
%  SSP-RK2.
%
%  ERROR SPLIT (functions err_deviation, err_diffusion, err_dispersion,
%  wrapped by dd_metrics; computed for EVERY limiter, on the single grid
%  AND on every grid of the convergence study):
%     f = numerical fluctuation (q - q_inf), g = exact fluctuation
%     ||f-g||^2 = (||f|| - ||g||)^2 + 2 ||f|| ||g|| (1 - cos(theta))
%                 '---- diffusion ---'   '------- dispersion --------'
%     deviation  = ||f-g|| / ||g||                   (total relative L2 error)
%     diffusion  = | ||f|| - ||g|| | / ||g||         (amplitude error)
%     dispersion = sqrt(2 amp (1-cos theta)), amp = ||f||/||g||  (phase/shape error)
%     deviation^2 = diffusion^2 + dispersion^2
%  Groups: 1 = rho, 2 = velocity vector (u,v), 3 = p.
% =====================================================================
% ---- gas properties --------------------------------------------------
gam   = 1.4;          
% ratio of specific heats
R_gas = 1.0;          
CFL   = 0.4;          
% non-dimensional gas constant
% Rusanov + RK2 (0.4 to 0.5)
limiter_names = {'minmod', 'VanLeer', 'MC', 'SuperBee'};
nlim = numel(limiter_names);
dd_names = {'rho', 'vel', 'p'};                         
dd_comp  = {'deviation', 'diffusion', 'dispersion'};    
% error-split variable groups
% error-split components
% =====================================================================
%  ISENTROPIC VORTEX : parameters
% =====================================================================
vortex_case = 'isentropic';
xst = 0.0;  xen = 10.0;         
% domain (periodic)
yst = 0.0;  yen = 10.0;
xc  = 5.0;  yc  = 5.0;          
beta = 5.0;                     
qInf = [1.0, 1.0, 1.0, 1.0];    
% initial vortex centre
% vortex strength
% free stream [rho, u, v, p]  (vortex is advected)
case_label = sprintf('isentropic vortex, beta = %g', beta);
nx = 80;  ny = 80;              
% grid for the contour / centreline plots
ten      = 1.0;                 
ten_conv = 1.0;                 
nx_list  = [80 160 240 360];
conv_var = 1;                   
print_vars = [1 4];             
% use 10.0 for one full period
% end time of the convergence study
% convergence plots: 1 rho, 2 u, 3 v, 4 p
% variables printed in the order tables
fprintf('\n#################  %s  #################\n', case_label);
% =====================================================================
%  PART A : single-grid run and limiter comparison
% =====================================================================
q0 = set_initial_condition(nx, ny, qInf, xst, xen, yst, yen, xc, yc, beta, gam, R_gas);
[~, ~, dx, dy] = grid_setup(nx, ny, xst, xen, yst, yen);
mass0 = sum(sum(q0(:,:,1))) * dx * dy;
xcell = xst + ((1:nx) - 0.5) * dx;
ycell = yst + ((1:ny) - 0.5) * dy;
[Q, qex, t, dx, dy, it] = run_vortex(nx, ny, qInf, xst, xen, yst, yen, ...
                                     xc, yc, beta, gam, R_gas, CFL, ten, true);
fprintf('%s: nx = %d, ny = %d, CFL = %.2f, %d steps, final t = %.5f\n\n', ...
        case_label, nx, ny, CFL, it, t);
% ---- exact solution at the final time (centre location for plots) -----
Lx = xen - xst;   Ly = yen - yst;
xc_t = xst + mod(xc + qInf(2)*t - xst, Lx);
yc_t = yst + mod(yc + qInf(3)*t - yst, Ly);
spd_ex = rel_speed(qex, qInf);                 
% |velocity - background|
Mex = spd_ex ./ sqrt(gam * qex(:,:,4) ./ qex(:,:,1));
% ---- flux limiter comparison (L1, L2, Linf norms & vortex-core metrics) 
spd_lim = cell(1, nlim);
M_lim   = cell(1, nlim);
% Columns: 1 = rho, 2 = u, 3 = v, 4 = p, 5 = |u - u_background|
L1_err    = zeros(nlim, 5);
L2_err    = zeros(nlim, 5);
Linf_err  = zeros(nlim, 5);
mass_err  = zeros(nlim, 1);
% vortex-core metrics: [pressure amplitude, peak speed, kinetic energy]
core_fun   = @(q, spd) [max(q(:,:,4),[],'all') - min(q(:,:,4),[],'all'), ...
                        max(spd,[],'all'), ...
                        0.5 * sum(sum(q(:,:,1) .* spd.^2)) * dx * dy];
exact_core = core_fun(qex, spd_ex);
core_val   = zeros(nlim, 3);
core_rel   = zeros(nlim, 3);                   
% relative difference in percent
fprintf('==================== FLUX LIMITER ERROR COMPARISON ====================\n');
for m = 1:nlim
    spd_lim{m} = rel_speed(Q{m}, qInf);
    M_lim{m}   = spd_lim{m} ./ sqrt(gam * Q{m}(:,:,4) ./ Q{m}(:,:,1));
    err_q = abs(Q{m} - qex);
    err_s = abs(spd_lim{m} - spd_ex);
    L1_err(m, 1:4)   = squeeze(sum(sum(err_q, 1), 2))' * dx * dy;
    L1_err(m, 5)     = sum(sum(err_s)) * dx * dy;
    L2_err(m, 1:4)   = sqrt(squeeze(sum(sum(err_q.^2, 1), 2))' * dx * dy);
    L2_err(m, 5)     = sqrt(sum(sum(err_s.^2)) * dx * dy);
    Linf_err(m, 1:4) = squeeze(max(max(err_q, [], 1), [], 2))';
    Linf_err(m, 5)   = max(max(err_s));
    core_val(m, :) = core_fun(Q{m}, spd_lim{m});
    core_rel(m, :) = 100 * abs(core_val(m, :) - exact_core) ./ exact_core;
    mass_err(m) = sum(sum(Q{m}(:,:,1))) * dx * dy - mass0;
    fprintf('%-9s | L1: rho=%.3e  u=%.3e  v=%.3e  p=%.3e  |u|=%.3e | dM=%.2e\n', ...
            limiter_names{m}, L1_err(m,1), L1_err(m,2), L1_err(m,3), L1_err(m,4), L1_err(m,5), ...
            mass_err(m));
    fprintf('          | L2: rho=%.3e  p=%.3e  |u|=%.3e | Linf: rho=%.3e  p=%.3e  |u|=%.3e\n', ...
            L2_err(m,1), L2_err(m,4), L2_err(m,5), Linf_err(m,1), Linf_err(m,4), Linf_err(m,5));
end
fprintf('\n------ VORTEX CORE METRICS (percent difference w.r.t. exact) --------\n');
fprintf('Exact     | p-amplitude = %.4e   peak |u| = %.4f   KE = %.4e\n', ...
        exact_core(1), exact_core(2), exact_core(3));
for m = 1:nlim
    fprintf('%-9s | p-amplitude: %6.2f %%   peak |u|: %6.2f %%   KE: %6.2f %%  (KE retained = %.1f %%)\n', ...
            limiter_names{m}, core_rel(m,1), core_rel(m,2), core_rel(m,3), ...
            100*core_val(m,3)/exact_core(3));
end
fprintf('=======================================================================\n');
% ---- DEVIATION / DIFFUSION / DISPERSION on the single grid --------------
% dd_single(limiter, component [dev dis dsp], group [rho vel p])
dd_single       = zeros(nlim, 3, 3);
dd_single_amp   = zeros(nlim, 3);
dd_single_theta = zeros(nlim, 3);
for m = 1:nlim
    ddm = dd_metrics(Q{m}, qex, qInf, dx, dy);
    dd_single(m,1,:)     = ddm.dev;
    dd_single(m,2,:)     = ddm.dis;
    dd_single(m,3,:)     = ddm.dsp;
    dd_single_amp(m,:)   = ddm.amp;
    dd_single_theta(m,:) = ddm.theta;
end
fprintf('\n====== DEVIATION / DIFFUSION / DISPERSION (%s, nx = %d, t = %.3f) ======\n', ...
        vortex_case, nx, t);
for k = 1:3
    fprintf('Variable group: %s\n', dd_names{k});
    fprintf('  %-9s %11s %11s %11s %10s %10s\n', 'Limiter', 'deviation', 'diffusion', ...
            'dispersion', 'amp-1', 'theta[deg]');
    for m = 1:nlim
        fprintf('  %-9s %11.3e %11.3e %11.3e %10.3e %10.3e\n', limiter_names{m}, ...
                dd_single(m,1,k), dd_single(m,2,k), dd_single(m,3,k), ...
                dd_single_amp(m,k) - 1, rad2deg(dd_single_theta(m,k)));
    end
end
fprintf('=======================================================================\n');
% ---- contour & centreline plots -----------------------------------------
fields   = [{qex}, Q];
spd_f    = [{spd_ex}, spd_lim];
M_f      = [{Mex}, M_lim];
titles   = [{'Exact'}, limiter_names];
styles   = {'r-o', 'b-s', 'g-^', 'm-d'};
[~, jmid] = min(abs(ycell - yc_t));
ymid      = ycell(jmid);
% VELOCITY MAGNITUDE CONTOURS
s_lo = 0;   s_hi = max(max(spd_ex));
figure('Name', [vortex_case ' - Velocity magnitude contours'], 'Position', [50 450 1200 650]);
for k = 1:5
    subplot(2, 3, k);
    contourf(xcell, ycell, spd_f{k}', 20, 'LineStyle', 'none');
    axis equal tight;  caxis([s_lo s_hi]);  colorbar;
    xlabel('x'); ylabel('y');
    title(sprintf('|u - u_{bg}|: %s  (t = %.2f)', titles{k}, t));
end
% PRESSURE CONTOURS
p_lo = min(min(qex(:,:,4)));     p_hi = max(max(qex(:,:,4)));
figure('Name', [vortex_case ' - Pressure contours'], 'Position', [100 400 1200 650]);
for k = 1:5
    subplot(2, 3, k);
    contourf(xcell, ycell, fields{k}(:,:,4)', 20, 'LineStyle', 'none');
    axis equal tight;  caxis([p_lo p_hi]);  colorbar;
    xlabel('x'); ylabel('y');
    title(sprintf('p: %s  (t = %.2f)', titles{k}, t));
end
% DENSITY CONTOURS (colour range spans the exact and all numerical fields)
rho_all = cellfun(@(f) f(:,:,1), fields, 'UniformOutput', false);
rho_lo  = min(cellfun(@(r) min(r(:)), rho_all));
% 20 contour bands
rho_hi  = max(cellfun(@(r) max(r(:)), rho_all));
rho_lev = linspace(rho_lo, rho_hi, 21);                 
figure('Name', [vortex_case ' - Density contours'], 'Position', [120 380 1200 650]);
for k = 1:5
    subplot(2, 3, k);
    contourf(xcell, ycell, fields{k}(:,:,1)', rho_lev, 'LineStyle', 'none');
    axis equal tight;  caxis([rho_lo rho_hi]);  colorbar;
    xlabel('x'); ylabel('y');
    title(sprintf('\\rho: %s  (t = %.2f)', titles{k}, t));
end
% MACH NUMBER CONTOURS
M_hi = max(max(Mex));
figure('Name', [vortex_case ' - Mach number contours'], 'Position', [150 350 1200 650]);
for k = 1:5
    subplot(2, 3, k);
    contourf(xcell, ycell, M_f{k}', 20, 'LineStyle', 'none');
    axis equal tight;  caxis([0 M_hi]);  colorbar;
    xlabel('x'); ylabel('y');
    title(sprintf('Mach: %s  (t = %.2f)', titles{k}, t));
end
% CENTRELINE PROFILES (azimuthal velocity v, pressure, density along y = yc)
figure('Name', [vortex_case ' - Centreline Profiles (azimuthal velocity, Pressure, Density)'], ...
       'Position', [80 100 1400 430]);
subplot(1, 3, 1);
plot(xcell, qex(:,jmid,3) - qInf(3), 'k-', 'LineWidth', 1.8); hold on;
for m = 1:nlim
    plot(xcell, Q{m}(:,jmid,3) - qInf(3), styles{m}, 'MarkerSize', 4, 'LineWidth', 1.1);
end
xlabel('x'); ylabel('v - v_{bg}  (= signed u_\theta on this cut)'); grid on;
title(sprintf('v along y = %.3f', ymid));
legend([{'Exact'}, limiter_names], 'Location', 'best');
subplot(1, 3, 2);
plot(xcell, qex(:,jmid,4), 'k-', 'LineWidth', 1.8); hold on;
for m = 1:nlim
    plot(xcell, Q{m}(:,jmid,4), styles{m}, 'MarkerSize', 4, 'LineWidth', 1.1);
end
xlabel('x'); ylabel('Pressure p'); grid on;
title(sprintf('Pressure p along y = %.3f', ymid));
legend([{'Exact'}, limiter_names], 'Location', 'best');
subplot(1, 3, 3);
plot(xcell, qex(:,jmid,1), 'k-', 'LineWidth', 1.8); hold on;
for m = 1:nlim
    plot(xcell, Q{m}(:,jmid,1), styles{m}, 'MarkerSize', 4, 'LineWidth', 1.1);
end
xlabel('x'); ylabel('Density \rho'); grid on;
title(sprintf('Density \\rho along y = %.3f', ymid));
legend([{'Exact'}, limiter_names], 'Location', 'best');
sgtitle(sprintf('1D Centreline Profiles (%s, nx = %d, CFL = %.2f, t = %.2f)', ...
                case_label, nx, CFL, t));
% QUANTITATIVE LIMITER COMPARISON
figure('Name', [vortex_case ' - Flux Limiter Quantitative Comparison'], ...
       'Position', [200 120 1150 450]);
subplot(1, 2, 1);
bar_data = [L1_err(:, [2, 4, 5]), L2_err(:, [2, 4, 5])];
bar(bar_data);
set(gca, 'XTickLabel', limiter_names, 'YScale', 'log');
ylabel('Global Error Norm'); grid on;
title(sprintf('Limiter L_1 and L_2 Error Norms at t = %.2f', t));
legend({'L_1(u)', 'L_1(p)', 'L_1(|u|)', 'L_2(u)', 'L_2(p)', 'L_2(|u|)'}, 'Location', 'northeast');
subplot(1, 2, 2);
bar(core_rel);
set(gca, 'XTickLabel', limiter_names);
ylabel('Relative difference w.r.t. exact [%]'); grid on;
title('Vortex-core metrics (Lower = Better)');
legend({'p amplitude', 'peak |u|', 'kinetic energy'}, 'Location', 'northwest');
% DEVIATION / DIFFUSION / DISPERSION bar charts (single grid)
figure('Name', [vortex_case ' - Deviation, diffusion, dispersion (single grid)'], ...
       'Position', [220 140 1200 420]);
for k = 1:3
    subplot(1, 3, k);
    bar(squeeze(dd_single(:,:,k)));          
% nlim x 3 : dev, dis, dsp
    set(gca, 'XTickLabel', limiter_names, 'YScale', 'log'); grid on;
    ylabel('relative error');
    title(sprintf('%s, nx = %d, t = %.2f', dd_names{k}, nx, t));
    legend(dd_comp, 'Location', 'best');
end
sgtitle(sprintf('Error split by limiter: %s', case_label));
% =====================================================================
%  PART B : grid-convergence study (observed order of accuracy)
% =====================================================================
ng         = numel(nx_list);
h_list     = (xen - xst) ./ nx_list(:);          
% column vector, dx = dy
var_names  = {'rho', 'u', 'v', 'p'};
norm_names = {'L1', 'L2', 'Linf'};
% conv_err(grid, limiter, norm [1=L1 2=L2 3=Linf], variable [rho u v p])
conv_err = zeros(ng, nlim, 3, 4);
% dd_conv(grid, limiter, component [1 dev | 2 dis | 3 dsp], group [rho vel p])
dd_conv  = zeros(ng, nlim, 3, 3);
dd_amp   = zeros(ng, nlim, 3);
dd_theta = zeros(ng, nlim, 3);
fprintf('\nRunning convergence study on grids: %s\n', mat2str(nx_list));
for g = 1:ng
    tic;
    [Qg, qexg, ~, dxg, dyg, nstep] = run_vortex(nx_list(g), nx_list(g), qInf, ...
        xst, xen, yst, yen, xc, yc, beta, gam, R_gas, CFL, ten_conv, false);
    for m = 1:nlim
        e = abs(Qg{m} - qexg);
        for k = 1:4
            ek = e(:,:,k);
            conv_err(g,m,1,k) = sum(ek(:)) * dxg * dyg;              
            conv_err(g,m,2,k) = sqrt(sum(ek(:).^2) * dxg * dyg);     
            conv_err(g,m,3,k) = max(ek(:));                          
        end
        ddg = dd_metrics(Qg{m}, qexg, qInf, dxg, dyg);               
% dispersion
        dd_conv(g,m,1,:) = ddg.dev;
        dd_conv(g,m,2,:) = ddg.dis;
        dd_conv(g,m,3,:) = ddg.dsp;
        dd_amp(g,m,:)    = ddg.amp;
        dd_theta(g,m,:)  = ddg.theta;
    end
% L1
% L2
% Linf
% deviation / diffusion / 
    fprintf('  nx = %4d done  (%d steps, %.1f s)\n', nx_list(g), nstep, toc);
end
% ---- observed order: pairwise and least-squares fit ---------------------
order_pair = zeros(ng-1, nlim, 3, 4);   
order_fit  = zeros(nlim, 3, 4);         
for m = 1:nlim
    for n = 1:3
        for k = 1:4
            E = conv_err(:,m,n,k);
% between successive grids
% slope of log(err) vs log(h)
            order_pair(:,m,n,k) = log(E(1:end-1) ./ E(2:end)) ./ ...
                                  log(h_list(1:end-1) ./ h_list(2:end));
            if all(isfinite(E)) && all(E > 0)
                pf = polyfit(log(h_list), log(E), 1);
                order_fit(m,n,k) = pf(1);
            else
                order_fit(m,n,k) = NaN;      
% limiter failed (NaN) on some grid
            end
        end
    end
end
% ---- detailed tables (rho and p; use 1:4 for all variables) --------------
fprintf('\n=================== OBSERVED ORDER OF CONVERGENCE ===================\n');
for k = print_vars
    fprintf('\n--- Variable: %s ---\n', var_names{k});
    for m = 1:nlim
        fprintf('%s\n', limiter_names{m});
        fprintf('   nx       h        L1_err        L2_err       Linf_err    | p(L1)  p(L2)  p(Linf)\n');
        for g = 1:ng
            if g == 1
                fprintf('  %4d  %.5f  %.5e  %.5e  %.5e |    -      -      -\n', ...
                    nx_list(g), h_list(g), conv_err(g,m,1,k), conv_err(g,m,2,k), ...
                    conv_err(g,m,3,k));
            else
                fprintf('  %4d  %.5f  %.5e  %.5e  %.5e | %5.2f  %5.2f  %5.2f\n', ...
                    nx_list(g), h_list(g), conv_err(g,m,1,k), conv_err(g,m,2,k), ...
                    conv_err(g,m,3,k), ...
                    order_pair(g-1,m,1,k), order_pair(g-1,m,2,k), order_pair(g-1,m,3,k));
            end
        end
        fprintf('  Least-squares fit order:  L1 = %.2f   L2 = %.2f   Linf = %.2f\n', ...
                order_fit(m,1,k), order_fit(m,2,k), order_fit(m,3,k));
    end
end
fprintf('=====================================================================\n');
% ---- summary of fitted orders for every variable -------------------------
for k = 1:4
    fprintf('\nFitted order (%s):\n%-10s %8s %8s %8s\n', var_names{k}, 'Limiter', 'L1', 'L2', ...
            'Linf');
    for m = 1:nlim
        fprintf('%-10s %8.2f %8.2f %8.2f\n', limiter_names{m}, ...
                order_fit(m,1,k), order_fit(m,2,k), order_fit(m,3,k));
    end
end
% ---- log-log convergence plots -------------------------------------------
figure('Name', [vortex_case ' - Grid convergence'], 'Position', [120 120 1400 450]);
markers = {'o','s','^','d'};
for n = 1:3
    subplot(1,3,n);
    for m = 1:nlim
        loglog(h_list, conv_err(:,m,n,conv_var), ['-' markers{m}], 'LineWidth', 1.4); hold on;
    end
    E0 = conv_err(1,1,n,conv_var);
    loglog(h_list, E0*(h_list/h_list(1)).^1, 'k--', 'LineWidth', 1.0);   
% 1st-order ref
% 2nd-order ref
    loglog(h_list, E0*(h_list/h_list(1)).^2, 'k:',  'LineWidth', 1.0);   
    grid on; xlabel('h = \Deltax');
    ylabel(sprintf('%s error (%s)', norm_names{n}, var_names{conv_var}));
    title(sprintf('%s convergence, %s, t = %.2f', norm_names{n}, var_names{conv_var}, ten_conv));
    legend([limiter_names, {'O(h)', 'O(h^2)'}], 'Location', 'southeast');
end
% ---- bar chart of fitted orders -------------------------------------------
figure('Name', [vortex_case ' - Fitted convergence order'], 'Position', [160 160 700 420]);
bar([order_fit(:,1,conv_var), order_fit(:,2,conv_var), order_fit(:,3,conv_var)]);
set(gca, 'XTickLabel', limiter_names);
ylabel('Observed order p'); grid on;
yline(2, 'k--'); yline(1, 'k:');
legend({'L_1', 'L_2', 'L_\infty'}, 'Location', 'southeast');
title(sprintf('Least-squares observed order of convergence (%s)', var_names{conv_var}));
% =====================================================================
%  PART C : deviation / diffusion / dispersion vs grid, every limiter
% =====================================================================
dd_order_fit = zeros(nlim, 3, 3);                 
% (limiter, component, group)
for m = 1:nlim
    for c = 1:3
        for k = 1:3
            dd_order_fit(m,c,k) = fit_order(h_list, dd_conv(:,m,c,k));
        end
    end
end
fprintf('\n====== DEVIATION / DIFFUSION / DISPERSION vs GRID (%s, t = %.2f) ======\n', ...
        vortex_case, ten_conv);
for k = 1:3
    fprintf('\n--- Variable group: %s ---\n', dd_names{k});
    for m = 1:nlim
        fprintf('%s\n', limiter_names{m});
        fprintf('   nx       h      deviation   diffusion  dispersion |   amp-1   theta[deg] | p(dev) p(dif) p(dsp)\n');
        for g = 1:ng
            if g == 1
                fprintf('  %4d  %.5f  %.4e  %.4e  %.4e | %9.2e %9.2e |   -      -      -\n', ...
                    nx_list(g), h_list(g), dd_conv(g,m,1,k), dd_conv(g,m,2,k), dd_conv(g,m,3,k), ...
                    dd_amp(g,m,k) - 1, rad2deg(dd_theta(g,m,k)));
            else
                pp = zeros(1,3);
                for c = 1:3
                    pp(c) = log(dd_conv(g-1,m,c,k) / dd_conv(g,m,c,k)) / log(h_list(g-1) / h_list(g));
                end
                fprintf('  %4d  %.5f  %.4e  %.4e  %.4e | %9.2e %9.2e | %5.2f  %5.2f  %5.2f\n', ...
                    nx_list(g), h_list(g), dd_conv(g,m,1,k), dd_conv(g,m,2,k), dd_conv(g,m,3,k), ...
                    dd_amp(g,m,k) - 1, rad2deg(dd_theta(g,m,k)), pp(1), pp(2), pp(3));
            end
        end
        fprintf('  Fitted order:  deviation = %.2f   diffusion = %.2f   dispersion = %.2f\n', ...
                dd_order_fit(m,1,k), dd_order_fit(m,2,k), dd_order_fit(m,3,k));
    end
end
fprintf('=====================================================================\n');
dd_var = 1 + (conv_var >= 2) + (conv_var == 4);   
% conv_var rho->1, u/v->2, p->3
figure('Name', [vortex_case ' - Deviation / diffusion / dispersion convergence'], ...
       'Position', [140 140 1400 450]);
for c = 1:3
    subplot(1,3,c);
    for m = 1:nlim
        loglog(h_list, squeeze(dd_conv(:,m,c,dd_var)), ['-' markers{m}], 'LineWidth', 1.4); hold on;
    end
    E0 = dd_conv(1,1,c,dd_var);
    loglog(h_list, E0*(h_list/h_list(1)).^1, 'k--', 'LineWidth', 1.0);
    loglog(h_list, E0*(h_list/h_list(1)).^2, 'k:',  'LineWidth', 1.0);
    grid on; xlabel('h = \Deltax');
    ylabel(sprintf('%s error (%s)', dd_comp{c}, dd_names{dd_var}));
    title(sprintf('%s, %s, t = %.2f', dd_comp{c}, dd_names{dd_var}, ten_conv));
    legend([limiter_names, {'O(h)', 'O(h^2)'}], 'Location', 'southeast');
end
sgtitle(sprintf('%s', case_label));
figure('Name', [vortex_case ' - Share of error from diffusion'], 'Position', [180 180 700 420]);
for m = 1:nlim
    share = dd_conv(:,m,2,dd_var).^2 ./ dd_conv(:,m,1,dd_var).^2;    
% diffusion^2 / deviation^2
    semilogx(h_list, share, ['-' markers{m}], 'LineWidth', 1.4); hold on;
end
grid on; ylim([0 1]); xlabel('h = \Deltax');
ylabel('diffusion^2 / deviation^2   (1 - value = dispersion share)');
title(sprintf('Diffusion share of error energy (%s)', dd_names{dd_var}));
legend(limiter_names, 'Location', 'best');
% =====================================================================
%  FINAL SUMMARY : deviation / diffusion / dispersion
% =====================================================================
fprintf('\n\n################ SUMMARY: DEVIATION / DIFFUSION / DISPERSION ################\n');
fprintf('\n%s  (single grid nx = %d, t = %.2f)\n', case_label, nx, t);
for k = 1:3
    fprintf('  group %-4s %-9s %11s %11s %11s\n', dd_names{k}, 'limiter', 'deviation', ...
            'diffusion', 'dispersion');
    for m = 1:nlim
        fprintf('             %-9s %11.3e %11.3e %11.3e\n', limiter_names{m}, ...
                dd_single(m,1,k), dd_single(m,2,k), dd_single(m,3,k));
    end
end
fprintf('  Finest grid (nx = %d):\n', nx_list(end));
for k = 1:3
    fprintf('  group %-4s %-9s %11s %11s %11s | fitted order dev/dif/dsp\n', dd_names{k}, ...
            'limiter', 'deviation', 'diffusion', 'dispersion');
    for m = 1:nlim
        fprintf('             %-9s %11.3e %11.3e %11.3e | %5.2f %5.2f %5.2f\n', limiter_names{m}, ...
                dd_conv(end,m,1,k), dd_conv(end,m,2,k), dd_conv(end,m,3,k), ...
                dd_order_fit(m,1,k), dd_order_fit(m,2,k), dd_order_fit(m,3,k));
    end
end
fprintf('#############################################################################\n');
% =====================================================================
%  LOCAL FUNCTIONS
% =====================================================================
% =====================================================================
%  ERROR SPLIT: DEVIATION / DIFFUSION / DISPERSION
%    f = numerical fluctuation field, g = exact fluctuation field (any size,
%    all components stacked), dA = dx*dy.
%    ||f-g||^2 = (||f||-||g||)^2 + 2||f|| ||g|| (1-cos(theta))
% =====================================================================
function e = err_deviation(f, g, dA)
% Total relative L2 error  ||f - g|| / ||g||
    e = sqrt(sum((f(:) - g(:)).^2) * dA) / sqrt(sum(g(:).^2) * dA);
end
function e = err_diffusion(f, g, dA)
% Diffusion (dissipation) error: relative amplitude error  | ||f|| - ||g|| | / ||g||
% (f smaller than g = numerical damping)
    nf = sqrt(sum(f(:).^2) * dA);
    ng = sqrt(sum(g(:).^2) * dA);
    e  = abs(nf - ng) / ng;
end
function [e, theta, amp] = err_dispersion(f, g, dA)
% Dispersion error: phase / shape error  sqrt( 2 amp (1 - cos(theta)) ),
% amp = ||f||/||g||,  cos(theta) = <f,g> / (||f|| ||g||).
    nf  = sqrt(sum(f(:).^2) * dA);
    ng  = sqrt(sum(g(:).^2) * dA);
    ip  = sum(f(:) .* g(:)) * dA;
    c   = min(max(ip / (nf * ng), -1), 1);      
    amp = nf / ng;
    e   = sqrt(2 * amp * (1 - c));
    theta = acos(c);
end
function s = dd_metrics(q, qex, qInf, dx, dy)
% clamp against round-off
% Deviation / diffusion / dispersion of the primitive state q w.r.t. qex for the
% fluctuations q - qInf.  Groups: 1 = rho, 2 = velocity vector (u,v), 3 = p.
% s.dev, s.dis, s.dsp, s.amp, s.theta are 1x3 (NaN if the limiter blew up).
    groups = {1, [2 3], 4};
    bg = reshape(qInf, 1, 1, 4);
    qf = q   - bg;
    gf = qex - bg;
    dA = dx * dy;
    s.dev = zeros(1,3);  s.dis = zeros(1,3);  s.dsp = zeros(1,3);
    s.amp = zeros(1,3);  s.theta = zeros(1,3);
    for k = 1:3
        f = qf(:,:,groups{k});
        g = gf(:,:,groups{k});
        s.dev(k) = err_deviation(f, g, dA);
        s.dis(k) = err_diffusion(f, g, dA);
        [s.dsp(k), s.theta(k), s.amp(k)] = err_dispersion(f, g, dA);
    end
end
function p = fit_order(h, E)
% least-squares slope of log(E) vs log(h); NaN if any error is non-finite or non-positive
    h = h(:);  E = E(:);
    if all(isfinite(E)) && all(E > 0)
        pf = polyfit(log(h), log(E), 1);
        p  = pf(1);
    else
        p = NaN;
    end
end
function [Q, qex, t, dx, dy, it] = run_vortex(nx, ny, qInf, xst, xen, yst, yen, ...
                                              xc, yc, beta, gam, R_gas, CFL, ten, verbose)
% Runs the vortex with all four limiters to time ten on an nx x ny grid.
% Q{1..4} = minmod, VanLeer, MC, SuperBee.  qex = exact solution at final time.
    [~, ~, dx, dy] = grid_setup(nx, ny, xst, xen, yst, yen);
    q0 = set_initial_condition(nx, ny, qInf, xst, xen, yst, yen, xc, yc, beta, gam, R_gas);
    nl = 4;
    Q  = repmat({q0}, 1, nl);
    alive = true(1, nl);          
    t = 0;  it = 0;
% a limiter that blows up is frozen as NaN, the others continue
    while t < ten - 1.0e-14
        dt = inf;
% common dt for all live limiters
        for m = find(alive)
            dt = min(dt, get_dt(Q{m}, gam, dx, dy, CFL));   
        end
        if t + dt > ten
            dt = ten - t;
        end
        for m = find(alive)
            Q{m} = timestep_SSP_RK2(Q{m}, dt, dx, dy, gam, m);
            if ~isreal(Q{m}) || any(~isfinite(Q{m}(:))) || ...
               any(reshape(Q{m}(:,:,[1 4]), [], 1) <= 0)
                warning('run_vortex:blowup', ...
                    'Limiter %d unstable on %dx%d grid: rho or p <= 0 at step %d, t = %.5f. Marked NaN.', ...
                    m, nx, ny, it + 1, t + dt);
                Q{m}     = NaN(size(q0));
                alive(m) = false;
            end
        end
        if ~any(alive), break; end
        t  = t + dt;
        it = it + 1;
        if verbose && mod(it, 500) == 0
            fprintf('step %5d   t = %.4f   dt = %.5f\n', it, t, dt);
        end
    end
    Lx = xen - xst;   Ly = yen - yst;
    xc_t = xst + mod(xc + qInf(2)*t - xst, Lx);
    yc_t = yst + mod(yc + qInf(3)*t - yst, Ly);
    qex  = set_initial_condition(nx, ny, qInf, xst, xen, yst, yen, xc_t, yc_t, beta, gam, R_gas);
end
function [x, y, dx, dy] = grid_setup(nx, ny, xst, xen, yst, yen)
dx = (xen - xst) / nx;
dy = (yen - yst) / ny;
x  = xst + (0:nx) * dx;
y  = yst + (0:ny) * dy;
end
% --------------------------------------------------------------------
%  ISENTROPIC VORTEX initial condition (also used for the exact solution,
%  with the vortex centred at the advected position (xc, yc))
% --------------------------------------------------------------------
function q = set_initial_condition(nx, ny, qInitial, ...
                                  xst, xen, yst, yen, xc, yc, beta, gam, R_gas)
% Smooth isentropic vortex advected with the free stream:
%   T = T_inf - (gam-1) beta^2 / (8 gam pi^2 R) exp(1 - r^2)
%   rho, p from the isentropic relations; (u, v) = free stream + rotation.
    dx = (xen - xst)/nx;
    dy = (yen - yst)/ny;
    x  = xst + ((1:nx) - 0.5)*dx;
    y  = yst + ((1:ny) - 0.5)*dy;
    [X, Y] = ndgrid(x, y);
    rho_inf = qInitial(1);  u_inf = qInitial(2);
    v_inf   = qInitial(3);  p_inf = qInitial(4);
    T_inf   = p_inf / (rho_inf*R_gas);
    Lxd = xen - xst;   Lyd = yen - yst;
    dXc = X - xc;      dXc = dXc - Lxd * round(dXc / Lxd);   
    dYc = Y - yc;      dYc = dYc - Lyd * round(dYc / Lyd);
    r2  = dXc.^2 + dYc.^2;
% periodic distance
    T = T_inf - (gam-1)*beta^2/(8*gam*pi^2*R_gas) * exp(1 - r2);
    u = u_inf - beta/(2*pi) * exp((1 - r2)/2) .* dYc;
    v = v_inf + beta/(2*pi) * exp((1 - r2)/2) .* dXc;
    rho = rho_inf * (T/T_inf).^(1/(gam-1));
    p   = p_inf   * (T/T_inf).^(gam/(gam-1));
    q = cat(3, rho, u, v, p);
end
function s = rel_speed(q, qInf)
% speed relative to the uniform background velocity (= |u_theta| of vortex)
    s = sqrt((q(:,:,2) - qInf(2)).^2 + (q(:,:,3) - qInf(3)).^2);
end
function cwv = compute_wavespeed(q, gam)
c   = sqrt((gam * q(:,:,4)) ./ q(:,:,1));
u   = abs(q(:,:,2)); v = abs(q(:,:,3));
cwv = cat(3, u+c , v+c);
end
function E = eos_get_E_from_prho(q, gam)
p   = q(:,:,4);  u = q(:,:,2);  v = q(:,:,3); rho = q(:,:,1);
E   = (p ./ (gam - 1.0)) + (rho.*(u.^2 + v.^2))/2;
end
function p = eos_get_p_from_erho(rho, u, v, E, gam)
    p = (gam - 1.0) * (E - (rho.*(u.^2 + v.^2)/2));
end
function U = get_conserved_from_primitives(q, gam)
E   = eos_get_E_from_prho(q, gam);
rho = q(:,:,1);  u = q(:,:,2);  v = q(:,:,3);
U   = zeros(size(q));
U(:,:,1) = rho;
U(:,:,2) = rho .* u;
U(:,:,3) = rho .* v;
U(:,:,4) = E;
end
function q = get_primitives_from_conserved(U, gam)
    rho = U(:,:,1);
    u   = U(:,:,2) ./ rho;
    v   = U(:,:,3) ./ rho;
    E   = U(:,:,4);
    p   = eos_get_p_from_erho(rho, u, v, E, gam);
    q   = cat(3, rho, u, v, p);
end
function F = compute_flux_F(q, U)
E     = U(:,:,4);
rho_u = U(:,:,2);
p     = q(:,:,4);
v     = q(:,:,3);
u     = q(:,:,2);
F     = zeros(size(U));
F(:,:,1) = rho_u;
F(:,:,2) = rho_u .* u + p;
F(:,:,3) = rho_u .* v;
F(:,:,4) = (E + p) .* u;
end
function G = compute_flux_G(q, U)
p     = q(:,:,4);
E     = U(:,:,4);
v     = q(:,:,3);
u     = q(:,:,2);
rho_v = U(:,:,3);
G     = zeros(size(U));
G(:,:,1) = rho_v;
G(:,:,2) = rho_v .* u;
G(:,:,3) = (rho_v .* v + p);
G(:,:,4) = (E + p) .* v;
end
% =====================================================================
%  FLUX-LIMITED SPATIAL DISCRETISATION
%
%  Face flux (face i+1/2, between cells i and i+1), componentwise:
%       F_{i+1/2} = F_low + phi * (F_high - F_low)
%  with
%       F_low  = Rusanov flux of the cell values (1st order, upwind-like)
%              = 0.5*(F_i + F_{i+1}) - 0.5*a*(U_{i+1} - U_i)
%       F_high = central flux 0.5*(F_i + F_{i+1})       (2nd order)
%  so that
%       F_{i+1/2} = 0.5*(F_i + F_{i+1}) - 0.5*a*(1 - phi)*(U_{i+1} - U_i).
%  phi = 0 gives Rusanov, phi = 1 gives the central flux.  There is NO
%  reconstruction and NO slope: the limiter phi(r) acts on the flux.
%  The smoothness ratio is built from jumps of the conserved variables,
%       r- = (U_i - U_{i-1}) / (U_{i+1} - U_i),
%       r+ = (U_{i+2} - U_{i+1}) / (U_{i+1} - U_i),
%  and phi = min( phi(r-), phi(r+), 1 ).  Taking both sides keeps the scheme
%  symmetric (a system has waves going both ways) and phi <= 1 prevents
%  negative numerical dissipation.
% =====================================================================
function rhs = compute_rhs(q, dx, dy, gam, lim_id)
    U   = get_conserved_from_primitives(q, gam);
    F   = compute_flux_F(q, U);
    G   = compute_flux_G(q, U);
    cwv = compute_wavespeed(q, gam);
    Fh = limited_face_flux(F, U, cwv(:,:,1), 1, lim_id);   
    Gh = limited_face_flux(G, U, cwv(:,:,2), 2, lim_id);   
% faces i+1/2 in x (dimension 1)
% faces j+1/2 in y (dimension 2)
% flux at face i-1/2 is circshift(Fh, 1, dim); circshift makes the domain periodic
    rhs = -((Fh - circshift(Fh, 1, 1))/dx + (Gh - circshift(Gh, 1, 2))/dy);
end
function Fh = limited_face_flux(F, U, a_cell, dim, lim_id)
% Flux-limited numerical flux at the face between cell i and cell i+1 along dimension dim.
    Fp = circshift(F,      -1, dim);                 
% flux of cell i+1
    Up = circshift(U,      -1, dim);                 
    a  = max(a_cell, circshift(a_cell, -1, dim));    
    D  = Up - U;                                     
% state of cell i+1
% Rusanov wave speed at the face
% jump across this face
    Sm = limiter_phi_times_diff(circshift(D,  1, dim), D, lim_id);   
    Sp = limiter_phi_times_diff(circshift(D, -1, dim), D, lim_id);   
    Dlim = sign(D) .* min(min(abs(Sm), abs(Sp)), abs(D));            
    Fh = 0.5*(F + Fp) - 0.5 * a .* (D - Dlim);       
% phi(r-)*D
% phi(r+)*D
% phi*D with 0 <= phi <= 1
% = F_low + phi*(F_high - F_low)
end
function S = limiter_phi_times_diff(a, b, lim_id)
% Returns phi(r)*b with r = a/b  (a = neighbouring jump, b = jump at this face).
% Written in this product form so that b = 0 needs no special handling.
% lim_id: 1 = minmod, 2 = VanLeer, 3 = MC, 4 = SuperBee
    pos = (a .* b > 0);              
% phi = 0 where r <= 0 (extremum) or b = 0
    A = abs(a);  B = abs(b);  s = sign(b);
    switch lim_id
        case 1   
% minmod:   phi = min(1, r)
            S = pos .* s .* min(A, B);
        case 2   
% van Leer:  phi = 2r/(1+r)
            den = a + b;  den(~pos) = 1;
            S = pos .* (2 * a .* b ./ den);
        case 3   
% MC:        phi = max(0, min((1+r)/2, 2, 2r))
            S = pos .* s .* min(min(0.5*(A + B), 2*A), 2*B);
        case 4   
% SuperBee:  phi = max(0, min(2r,1), min(r,2))
            S = pos .* s .* max(min(2*A, B), min(A, 2*B));
        otherwise
            error('Unknown limiter id %d', lim_id);
    end
end
function dt = get_dt(q, gam, dx, dy, CFL)
    cwv = compute_wavespeed(q, gam);
    maxWaveSpeed = max(max(cwv(:,:,1)))/dx + max(max(cwv(:,:,2)))/dy;
    dt = CFL / (maxWaveSpeed + 1.0e-32);
end
function q_new = timestep_SSP_RK2(q, dt, dx, dy, gam, lim_id)
    U    = get_conserved_from_primitives(q, gam);
    rhs  = compute_rhs(q, dx, dy, gam, lim_id);
    U1   = U + dt * rhs;
    q1   = get_primitives_from_conserved(U1, gam);
    rhs1 = compute_rhs(q1, dx, dy, gam, lim_id);
    Un   = 0.5 * (U + U1 + dt * rhs1);
    q_new = get_primitives_from_conserved(Un, gam);
end
