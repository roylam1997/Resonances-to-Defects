%% plot_SH_continuation_story.m
% Plot a saved Swift--Hohenberg continuation branch together with a compact,
% ordered set of representative snapshots.
%
% Options for plotting:
%   'concave' : first point + direction switch + every mu1-fold +
%               midpoint between consecutive folds + final point.
%   'manual'  : use the indices listed in manual_indices, plus the switch.
%
% Edit only the USER SETTINGS block for normal use.

clear; close all; clc;

%% USER SETTINGS
plot_mode = 'manual';          % 'concave' or 'manual'
continuation_norm = 'L2';     % 'Linf' or 'L2' (unnormalized physical L2)

% Direction-switch point. Leave [] to infer from switch_after_accepted.
switch_idx = [];

% Concave settings
turn_dmu_tol        = [];       % [] = automatic tolerance
turn_min_separation = 5;

% Manual mode
manual_indices = [1 101 201 301 401 501 601 701 801 901 1009];
% for concave 6031, the paper used the concave option
% for all other examples the paper used the manual option
% for concave 3001, the paper used [1 171 233 449 581 968 1110 1673 1835 2613 2821 3859 4150 4385]
% for convex 6012, the paper used [1 301 913 3750 4650 5250 6200 6700 7624 8008]
% for convex 7041, the paper used [1 301 800 1600 3700 4100 4750 6175 6950 7141]
% for both faceting examples, the paper used [1 101 201 301 401 501 601 701 801 901 1009]

% Snapshot layout
snapshot_ncols = 4;
snapshot_fig_width  = 1200;
snapshot_tile_size  = 280;
snapshot_display_scale = 1.25;  % Window enlargement; font settings unchanged
color_scaling = 'individual';   % 'individual' or 'global'
show_colorbar = false;

% Continuation plot
show_mu1_star = true;
continuation_linewidth = 1.6;
continuation_marker_size = 7;

anchors = [ ...
    33 102 172
    67 147 195
    146 197 222
    209 229 240
    247 247 247
    253 219 199
    244 165 130
    214  96  77
    178  24  43 ] / 255;

ncol = 256;
x0 = linspace(0,1,size(anchors,1));
xq = linspace(0,1,ncol);
cbmap = interp1(x0,anchors,xq,'linear');

%% LOAD DATASET
[file_name,file_path] = uigetfile('*.mat', ...
    'Select saved Swift-Hohenberg continuation workspace');
if isequal(file_name,0)
    error('No workspace selected.');
end
S = load(fullfile(file_path,file_name));

required = {'branch_Us','branch_gamma','branch_normU','Nphi','sigma_nodes'};
for j = 1:numel(required)
    if ~isfield(S,required{j})
        error('Workspace is missing required variable "%s".',required{j});
    end
end

if isfield(S,'R_in')
    R_in = S.R_in;
else
    R_in = 0;
end

mu1 = R_in + S.branch_gamma(:).';
normU = S.branch_normU(:).';
n_branch = numel(mu1);

if numel(normU) ~= n_branch || numel(S.branch_Us) ~= n_branch
    error('branch_gamma, branch_normU, and branch_Us must have the same length.');
end

%% PAUL TOL BuRd DIVERGING COLORMAP

anchors = [ ...
     33 102 172
     67 147 195
    146 197 222
    209 229 240
    220 220 220
    253 219 199
    244 165 130
    214  96  77
    178  24  43 ] / 255;

ncol = 256;

% Narrower neutral region.
x0 = [0 0.18 0.34 0.46 0.50 0.54 0.66 0.82 1];
xq = linspace(0,1,ncol);

cbmap = interp1(x0,anchors,xq,'linear');

%% LOCATE DIRECTION SWITCH
if isempty(switch_idx)
    if isfield(S,'switch_after_accepted') && ~isempty(S.switch_after_accepted)
        % branch_Us{1} is the initial accepted nonzero state, while
        % accepted_count starts at zero. Thus accepted_count=n corresponds
        % to branch index n+1.
        switch_idx = round(S.switch_after_accepted) + 1;
    else
        switch_idx = infer_switch_from_mu2(S,n_branch);
    end
end

if isempty(switch_idx) || ~isfinite(switch_idx)
    warning(['Could not infer the direction-switch index automatically. ', ...
             'Set switch_idx manually in USER SETTINGS.']);
    switch_idx = NaN;
else
    switch_idx = min(max(round(switch_idx),1),n_branch);
end

% Print parameter values at the continuation-direction switch.
if isfinite(switch_idx)
    mu1_switch = mu1(switch_idx);

    if isfield(S,'branch_mu2') && numel(S.branch_mu2) >= switch_idx
        mu2_switch = S.branch_mu2(switch_idx);
    else
        mu2_switch = NaN;
    end

    fprintf('\nDirection switch:\n');
    fprintf('  index = %d\n',switch_idx);
    fprintf('  mu1   = %.10f\n',mu1_switch);
    fprintf('  mu2   = %.10f\n',mu2_switch);
end

%% DETECT mu1 TURNING POINTS
turn_idx = detect_mu1_turns(mu1,turn_dmu_tol,turn_min_separation);

%% CHOOSE SNAPSHOTS
switch lower(plot_mode)
    case 'concave'
        % Follow the full continuation order, including folds that occur
        % BEFORE the direction switch.
        %
        % Include:
        %   - the first point,
        %   - every detected mu1 turning point,
        %   - one midpoint between consecutive turning points,
        %   - the direction-switch point,
        %   - the final point.

        selected = 1;

        % Every detected turning point, including pre-switch turns.
        selected = [selected, turn_idx(:).'];

        % One midpoint between each pair of consecutive turning points.
        if numel(turn_idx) >= 2
            for k = 1:numel(turn_idx)-1
                selected(end+1) = round((turn_idx(k) + turn_idx(k+1))/2);
            end
        end

        % The point where continuation changes to the new parameter direction.
        if isfinite(switch_idx)
            selected(end+1) = switch_idx;
        end

        % Final point after the last fold/event.
        selected(end+1) = n_branch;

    case 'manual'
        if isempty(manual_indices)
            error('manual_indices is empty. Set it in USER SETTINGS.');
        end
        selected = manual_indices(:).';
        if isfinite(switch_idx)
            selected(end+1) = switch_idx;
        end

    otherwise
        error('Unknown plot_mode "%s". Use concave or manual.',plot_mode);
end

selected = round(selected);
selected = selected(selected >= 1 & selected <= n_branch);
selected = unique(selected,'sorted');

%% PHYSICAL L2 NORM ALONG THE BRANCH

% sigma_nodes may be stored in decreasing Chebyshev order.
[sigma_L2,ord_L2] = sort(S.sigma_nodes(:));
dphi_L2 = 2*pi/S.Nphi;

L2norm = zeros(1,n_branch);

for ii = 1:n_branch
    Uii = S.branch_Us{ii};
    Uii = Uii(:,ord_L2);

    gamma_i = S.branch_gamma(ii);

    % r = R_in + gamma*sigma,  dr = gamma*d_sigma
    % dx = r*dr*dphi = r*gamma*d_sigma*dphi
    r_i = R_in + gamma_i*sigma_L2;
    jac_i = r_i*gamma_i;

    int_phi_u2 = dphi_L2*sum(abs(Uii).^2,1).';
    L2sq = trapz(sigma_L2,jac_i.*int_phi_u2);

    L2norm(ii) = sqrt(max(L2sq,0));
end

% Area-normalized L2 norm = RMS amplitude.
domain_area = pi*(mu1.^2 - R_in^2);
L2rms = L2norm ./ sqrt(domain_area);

%% CONTINUATION DIAGRAM
switch lower(continuation_norm)
    case 'linf'
        ybranch = normU;
        use_L2 = false;
    case 'l2'
        ybranch = L2norm;
        use_L2 = true;
    otherwise
        error('Unknown continuation_norm "%s". Use Linf or L2.', ...
              continuation_norm);
end

% Use mu2 on the horizontal axis only when continuing in pure d2.
if isfield(S,'turn_to_d2_only') && S.turn_to_d2_only
    xbranch = S.branch_mu2(:).';
else
    xbranch = mu1;
end

figure('Color','w','Position',[100 100 760 540]);

plot(xbranch,ybranch,'k-','LineWidth',continuation_linewidth);
hold on;

plot(xbranch(selected),ybranch(selected),'ko', ...
    'MarkerFaceColor','w','MarkerSize',continuation_marker_size, ...
    'LineWidth',1.2);

for q = 1:numel(selected)
    idx = selected(q);

    if ~use_L2
        text(xbranch(idx),ybranch(idx),sprintf('  %d',q), ...
            'FontSize',10,'FontWeight','bold', ...
            'VerticalAlignment','bottom');
    elseif q == 1
        text(xbranch(idx),ybranch(idx),sprintf('  %d',q), ...
            'FontSize',10,'FontWeight','bold', ...
            'HorizontalAlignment','left', ...
            'VerticalAlignment','bottom');
    elseif q == 2
        text(xbranch(idx),ybranch(idx)+0.3,sprintf('  %d',q), ...
            'FontSize',10,'FontWeight','bold', ...
            'HorizontalAlignment','left', ...
            'VerticalAlignment','bottom');
    elseif q == 10
        text(xbranch(idx)-0.3,ybranch(idx)-0.35,sprintf('  %d',q), ...
            'FontSize',10,'FontWeight','bold', ...
            'HorizontalAlignment','left', ...
            'VerticalAlignment','top');
    else
        text(xbranch(idx),ybranch(idx),sprintf('  %d',q), ...
            'FontSize',10,'FontWeight','bold', ...
            'HorizontalAlignment','left', ...
            'VerticalAlignment','top');
    end
end

% Mark the direction switch separately.
if isfinite(switch_idx)
    plot(xbranch(switch_idx),ybranch(switch_idx),'rd', ...
        'MarkerFaceColor','r','MarkerSize',10,'LineWidth',1.5);

    if use_L2
        dx = 0.25;
        text(xbranch(switch_idx)+dx,ybranch(switch_idx),'direction switch', ...
            'Color','r','FontSize',10,'FontWeight','bold', ...
            'HorizontalAlignment','left', ...
            'VerticalAlignment','top');
    else
        text(xbranch(switch_idx),ybranch(switch_idx),'  direction switch', ...
            'Color','r','FontSize',10,'FontWeight','bold', ...
            'VerticalAlignment','top');
    end
end

% Mark the appropriate resonant parameter value.
if isfield(S,'turn_to_d2_only') && S.turn_to_d2_only
    if use_L2
        xline(S.mu2_star,'--', ...
            'Color',[0.85 0.33 0.10], ...
            'LineWidth',1.2);
        yl = ylim;
        text(S.mu2_star-0.25, yl(1)+0.05*range(yl), '$\mu_2^*$', ...
            'Interpreter','latex', ...
            'Color',[0.85 0.33 0.10], ...
            'FontSize',10, ...
            'HorizontalAlignment','right', ...
            'VerticalAlignment','bottom');
    else
        xline(S.mu2_star,'--','\mu_2^*', ...
            'LineWidth',1.0,'LabelVerticalAlignment','bottom');
    end
else
    if show_mu1_star
        if use_L2
            xline(S.mu1_star,'--', ...
                'Color',[0.85 0.33 0.10], ...
                'LineWidth',1.2);
            yl = ylim;
            text(S.mu1_star-0.25, yl(1)+0.05*range(yl), '$\mu_1^*$', ...
                'Interpreter','latex', ...
                'Color',[0.85 0.33 0.10], ...
                'FontSize',10, ...
                'HorizontalAlignment','right', ...
                'VerticalAlignment','bottom');
        else
            xline(S.mu1_star,'--','\mu_1^*', ...
                'LineWidth',1.0,'LabelVerticalAlignment','bottom');
        end
    end
end

fprintf('  mu1_star   = %.10f\n',S.mu1_star);
fprintf('  mu2_star   = %.10f\n',S.mu2_star);

if isfield(S,'turn_to_d2_only') && S.turn_to_d2_only
    if use_L2
        xlabel('$\mu_2$','Interpreter','latex','FontSize',14);
    else
        xlabel('\mu_2','FontSize',14);
    end
else
    if use_L2
        xlabel('$\mu_1$','Interpreter','latex','FontSize',14);
    else
        xlabel('\mu_1','FontSize',14);
    end
end

if use_L2
    ylabel('$\|U\|_{L^2}$', ...
        'Interpreter','latex','FontSize',14);
    xlim([xbranch(1)-1, max(xbranch)+1]);
    ylim([min(L2norm), max(L2norm) + 3]);
else
    ylabel('||U||_\infty','FontSize',14);
end

grid off;
box off;

%% SNAPSHOTS IN CONTINUATION ORDER
n_snap = numel(selected);
ncols = min(snapshot_ncols,n_snap);
nrows = ceil(n_snap/ncols);
fig_h = max(420,nrows*snapshot_tile_size);

snapshot_fig = figure('Color','w', ...
    'Position',[50 50 snapshot_fig_width fig_h]);
tl = tiledlayout(nrows,ncols,'TileSpacing','compact','Padding','compact');

global_clim = 0;
if strcmpi(color_scaling,'global')
    for q = 1:n_snap
        global_clim = max(global_clim,max(abs(S.branch_Us{selected(q)}(:))));
    end
end

theta = (0:S.Nphi-1)'*(2*pi/S.Nphi);

for q = 1:n_snap
    idx = selected(q);
    U = S.branch_Us{idx};
    gamma = S.branch_gamma(idx);
    r = R_in + gamma*S.sigma_nodes(:).';

    theta_plot = [theta; 2*pi];
    U_plot = [U; U(1,:)];
    [R,TH] = meshgrid(r,theta_plot);
    X = R.*cos(TH);
    Y = R.*sin(TH);

    ax = nexttile(tl);
    surf(ax,X,Y,zeros(size(U_plot)),U_plot,'EdgeColor','none');
    view(ax,2);
    axis(ax,'equal');
    axis(ax,'tight');
    axis(ax,'off');

    if strcmpi(color_scaling,'global')
        if global_clim > 0
            clim(ax,[-global_clim global_clim]);
        end
    else
        ci = max(abs(U(:)));
        if ci > 0
            clim(ax,[-ci ci]);
        end
    end

    title(ax,sprintf('%d',q),'FontSize',60,'FontWeight','bold');

    if show_colorbar
        colorbar(ax);
    end
end

colormap(gcf,cbmap);

% Enlarge the on-screen canvas while retaining the original paper dimensions.
enlarge_snapshot_window(snapshot_fig,snapshot_display_scale);

%% PRINT EXACT INDICES USED
fprintf('\n=== Selected snapshots (%s mode) ===\n',lower(plot_mode));
fprintf(' No.      index          mu1           ||U||inf\n');
fprintf('-------------------------------------------------\n');
for q = 1:n_snap
    idx = selected(q);
    fprintf('%3d   %8d    %11.6f    %.6e\n', ...
        q,idx,mu1(idx),normU(idx));
end

if isfinite(switch_idx)
    fprintf('\nDirection switch: branch index %d, mu1 = %.8f\n', ...
        switch_idx,mu1(switch_idx));
end

fprintf('\nDetected mu1 turning-point indices:\n');
disp(turn_idx);

%%
% Use only points after the switch to pure d2.
idx_large = switch_idx:n_branch;

mu2_large = S.branch_mu2(idx_large);
scaled_norm = S.branch_normU(idx_large)./sqrt(mu2_large);

figure('Color','w','Position',[100 100 700 500]);
plot(mu2_large,scaled_norm,'k-','LineWidth',1.8);
grid on; box on;

xlabel('\mu_2','FontSize',14);
ylabel('$\|U\|_\infty/\sqrt{\mu_2}$', 'Interpreter','latex','FontSize',14);

%% CHECK LARGE-mu2 RESCALING: v = U/sqrt(mu2)

% Use only selected snapshots with positive mu2.
idx_rescale = selected(4:8);

% Optional: keep only later snapshots, e.g.
% idx_rescale = idx_rescale(end-4:end);

n_rescale = numel(idx_rescale);
ncols = min(4,n_rescale);
nrows = ceil(n_rescale/ncols);

% First determine ONE common color scale for all rescaled snapshots.
vmax = 0;
for q = 1:n_rescale
    idx = idx_rescale(q);
    V = S.branch_Us{idx} / sqrt(S.branch_mu2(idx));
    vmax = max(vmax,max(abs(V(:))));
end

figure('Color','w','Position',[50 50 1200 280*nrows]);
tl2 = tiledlayout(nrows,ncols,'TileSpacing','compact','Padding','compact');

theta = (0:S.Nphi-1)'*(2*pi/S.Nphi);

for q = 1:n_rescale
    idx = idx_rescale(q);

    V = S.branch_Us{idx} / sqrt(S.branch_mu2(idx));
    gamma = S.branch_gamma(idx);
    r = R_in + gamma*S.sigma_nodes(:).';

    theta_plot = [theta; 2*pi];
    V_plot = [V; V(1,:)];

    [R,TH] = meshgrid(r,theta_plot);
    X = R.*cos(TH);
    Y = R.*sin(TH);

    ax = nexttile(tl2);
    surf(ax,X,Y,zeros(size(V_plot)),V_plot,'EdgeColor','none');
    view(ax,2);
    axis(ax,'equal');
    axis(ax,'tight');
    axis(ax,'off');
    clim(ax,[-vmax vmax]);

    title(ax,sprintf('\\mu_2 = %.2f',S.branch_mu2(idx)), ...
        'FontSize',14,'FontWeight','bold');
end

colormap(gcf,cbmap);

%% LOCAL FUNCTIONS
function idx = detect_mu1_turns(mu1,dmu_tol,min_sep)
% Detect reversals of mu1 along continuation order.

    mu1 = mu1(:);
    dmu = diff(mu1);

    if isempty(dmu_tol)
        scale = max(1,max(mu1)-min(mu1));
        dmu_tol = max(1e-10,1e-7*scale);
    end

    s = sign(dmu);
    s(abs(dmu) <= dmu_tol) = 0;

    for k = 2:numel(s)
        if s(k)==0
            s(k)=s(k-1);
        end
    end
    for k = numel(s)-1:-1:1
        if s(k)==0
            s(k)=s(k+1);
        end
    end

    cand = find(s(1:end-1).*s(2:end) < 0) + 1;

    if isempty(cand)
        idx = [];
        return;
    end

    idx = cand(1);
    for k = 2:numel(cand)
        if cand(k)-idx(end) >= min_sep
            idx(end+1) = cand(k); %#ok<AGROW>
        else
            old = idx(end);
            new = cand(k);
            oldscore = abs(mu1(old)-0.5*(mu1(max(1,old-1))+mu1(min(numel(mu1),old+1))));
            newscore = abs(mu1(new)-0.5*(mu1(max(1,new-1))+mu1(min(numel(mu1),new+1))));
            if newscore > oldscore
                idx(end)=new;
            end
        end
    end
end

function idx = infer_switch_from_mu2(S,n_branch)
% Fallback for a switch to pure d1: mu2 should remain constant thereafter.

    idx = [];
    if ~isfield(S,'branch_mu2') || isempty(S.branch_mu2)
        return;
    end

    mu2 = S.branch_mu2(:);
    if numel(mu2) ~= n_branch || n_branch < 4
        return;
    end

    scale = max(1,max(abs(mu2)));
    tol = 1e-10*scale;

    for k = 2:n_branch-1
        if max(abs(mu2(k:end)-mu2(k))) <= tol
            idx = k;
            return;
        end
    end
end

function enlarge_snapshot_window(fig,display_scale)
% Change window dimensions without changing font sizes.
% Retain the original paper geometry for paper-based exports.

    if display_scale == 1
        return;
    end

    drawnow;

    paper_units = fig.PaperUnits;
    paper_position = fig.PaperPosition;
    paper_size = fig.PaperSize;

    % Freeze paper geometry before changing the on-screen canvas.
    fig.PaperPositionMode = 'manual';

    old_units = fig.Units;
    fig.Units = 'pixels';
    pos = fig.Position;

    % Keep the existing lower-left corner; enlarge the display canvas.
    pos(3:4) = display_scale*pos(3:4);
    fig.Position = pos;
    fig.Units = old_units;

    fig.PaperUnits = paper_units;
    fig.PaperSize = paper_size;
    fig.PaperPosition = paper_position;

    drawnow;
end