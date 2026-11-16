function swift_hohenberg_solver_fixed_disk_adaptive_bessel_capped()
%% Swift-Hohenberg on a disk: fixed-domain pseudo-arclength continuation
% Solves the steady-state Swift-Hohenberg equation on a disk with BCs u = Delta u = 0.
% Angular dependence is Fourier spectral; each Fourier mode uses a regular 
% Fourier-Bessel radial subspace on a fixed sigma-grid.
%
% Algorithm:
%   1. Select parameters and compute the codimension-2 crossing.
%   2. Build the fixed disk discretization and regular radial spaces.
%   3. Construct a Lyapunov-Schmidt mixed-mode seed.
%   4. Correct the seed by bordered Newton-GMRES.
%   5. Compute a branch tangent and continue by pseudo-arclength.
%   6. Adapt radial ranks if the physical residual leaks from the resolved space.
%   7. Save the generated data.
%
% U is Nphi x (Nr+1): column 1 is the outer boundary, column Nr+1 is the
% center, and int_s=2:Nr are PDE unknowns. Center values are reconstructed
% from disk regularity rather than imposed as boundary data.
%
% The residual uses R(U)=P F(PU)+(I-P)U, so residual, Jacobian, and
% preconditioner use the same modal projector.

clc; clear; close all;

% =========================================================================
% 1. PARAMETERS
% =========================================================================
R_in = 0;
l1 = 3;  l2 = 0;  k1 = 1;  k2 = 2;
N_ls = 200;
% Nr: radial grid size, Nphi: azimuthal grid size
Nr   = 120;   Nphi = 320;
c_param = 0;

% Manufactured-solution checks for the disk Laplacian.  This balanced validation
% version executes them once before continuation on exact outer-Dirichlet
% Bessel modes, including the corresponding biharmonic identity.
run_operator_tests = 1;

% Co-rotating frame speed (starts at 0, solved as unknown)
omega = 0;

% Newton / GMRES settings
% gmres_tol: tolerance in GMRES
% max_newton: maximum number of iterations Newton's method goes through before halving the step
% newton_tol: tolerance for convergence in Newton's method

% Phase condition / scale
scale             = 1;

% If save_data = true, generated data will be saved
save_data = false;

% Secant continuation parameters.
% NOTE: these numeric values will need re-tuning if l1,l2,k1,k2 are changed.

turn_to_d1_positive = 1; 
% turn_to_d1_positive = 1 means turn in the positive outer radius direction,
% turn_to_d1_positive = -1 means turn in the negative outer radius direction
% the turn in the parameter space happens immediately after switch_after_accepted # of 
% accepted steps in the initial parameter direction, and the new direction 
% depends on turn_to_d1_only (pure mu1 direction) and turn_to_d2_only (pure mu2 direction)
d1 = 1.0;
c_start = 1e-3; % In LS, (mu1, mu2) = (mu1_star, mu2_star) + c_start * (d1, d2)
c_step = 4.0e-2; % Stepsize in continuation
ramp_mult = 1.5; % Slight relaxation of Newton tolerance if needed
recover_mult = 0.95; % Slight tightening of Newton tolerance if applicable, e.g. after Newton tolerance has previously been relaxed
% In all the following runs, the ramp_mult and recover_mult variables are actually
% never invoked; they are just safeguards to prevent Newton tolerance from
% being too strict
step_penalty = 1/2; % if Newton fails, halve the continuation stepsize
arc_stop_thres = 5e-5; % minimum threshold for stepsize for continuation before stopping
new_d2 = 0.0;  % target d2 after the optional direction switch
angular_tail_stop = 1e-7; % maximum threshold for angular tail
max_newton   = 80; % maximum number of Newton iterations at each step of continuation
phys_tol = 1; % prevent omega from blowing up (never actually used)
radial_rank_max = 72; % maximum number of basis elements in each Fourier-Bessel subspace
faceting = false; % if true, the file runs the faceting example with l1 = 3, l2 = 0, k1 = 1, k2 = 2
if l1 == 3 && l2 == 0 && k1 == 1 && k2 == 2 && faceting == true
    % Faceting: triangle effect
    turn_to_d1_only = false;
    turn_to_d2_only = true;
    d2 = 10.0;
    delta1_final = 20.0; % the continuation stops after reaching mu1_star + delta1_final (if it gets there)
    newton_tol_base = 1.5e-8;
    newton_tol      = newton_tol_base;
    max_newton_tol = 1.0e-7; % maximum Newton tolerance threshold (never actually invoked)
    max_step = 4000; % maximum number of steps for continuation
    gmres_tol    = 5.0e-9;
    switch_after_accepted = 100;
    Nr   = 160;
    Nphi = 360;
    angular_tail_stop = 3e-8;
    radial_rank_max = 90;
elseif l1 == 4 && l2 == 0 && k1 == 1 && k2 == 2
    % Faceting: diamond/square effect
    turn_to_d1_only = false;
    turn_to_d2_only = true;
    d2 = 10.0;
    delta1_final = 10.0;
    newton_tol_base = 1.5e-8;
    newton_tol      = newton_tol_base;
    max_newton_tol = 1.0e-7;
    max_step = 10000;
    gmres_tol    = 5.0e-9;
    switch_after_accepted = 100;
    Nr   = 160;
    Nphi = 360;
    angular_tail_stop = 3e-8;
    radial_rank_max = 90;
elseif l1 == 3 && l2 == 0 && k1 == 1 && k2 == 2 && faceting == false
    % Concave disclination
    turn_to_d1_only = true;
    turn_to_d2_only = false;
    turn_to_d1_positive = -1;
    d2 = 10.0;
    delta1_final = 20.0;
    newton_tol_base = 1.5e-8;
    newton_tol      = newton_tol_base;
    max_newton_tol = 1.0e-7;
    max_step = 10000;
    gmres_tol    = 5.0e-9;
    switch_after_accepted = 170;
    max_newton   = 10;
    angular_tail_stop = 1e-7;
elseif l1 == 6 && l2 == 3 && k1 == 1 && k2 == 2
    % Concave disclination
    turn_to_d1_only = true;
    turn_to_d2_only = false;
    d2 = 0.314;
    delta1_final = 20.0;
    newton_tol_base = 3.0e-8;
    newton_tol      = newton_tol_base;
    max_newton_tol = 2.0e-7;
    max_step = 2800;
    switch_after_accepted = 750;
    gmres_tol    = 1.0e-8;
    angular_tail_stop = 1e-7;
elseif (l1 == 6 && l2 == 1 && k1 == 1 && k2 == 3) ...
    || (l1 == 7 && l2 == 4 && k1 == 1 && k2 == 2)
    % Convex disclinations
    turn_to_d1_only = true;
    turn_to_d2_only = false;
    d2 = 3.0;
    delta1_final = 20.0;
    newton_tol_base = 1.1e-8;
    newton_tol      = newton_tol_base;
    max_newton_tol = 3.0e-7;
    max_step = 15000;
    switch_after_accepted = 300;
    gmres_tol    = 1.0e-8;
    angular_tail_stop = 1e-7;
    max_newton   = 10;
end

if ~exist('d1','var')
    error('No parameter block matches interesting_case, l1, l2, k1, k2.');
end

% General defaults for cases that do not override the adaptive Newton-memory
% settings explicitly.
if ~exist('newton_tol_base','var')
    newton_tol_base = newton_tol;
end
if ~exist('recover_mult','var')
    recover_mult = 0.95;
end
if ~exist('switch_after_accepted','var')
    switch_after_accepted = inf;
end
if ~exist('phys_tol','var')
    phys_tol = inf;
end

% Keep the initial mixed-mode startup solve significantly more accurate
% than a possibly relaxed long-run continuation tolerance.  This prevents an
% O(1e-5) residual from being accepted as the starting branch point merely
% because newton_tol was loosened for large-domain continuation.
branch_newton_tol = min(newton_tol,2.5e-9);

fprintf('Parameters (Swift-Hohenberg, disk): R_in=%.2f  l1=%d  l2=%d  k1=%d  k2=%d\n', R_in,l1,l2,k1,k2);

% =========================================================================
% 2. CODIMENSION-2 CROSSING AND L-S COEFFICIENTS
% =========================================================================
% Disk eigenvalues are beta_{m,k}=j_{m,k}^2/mu1^2. At a nontrivial SH
% double crossing beta1+beta2=2, giving mu1_star explicitly.

j1 = besselj_zero(l1,k1);
j2 = besselj_zero(l2,k2);
mu1_star = sqrt((j1^2 + j2^2)/2);

beta1 = j1^2/mu1_star^2;
beta2 = j2^2/mu1_star^2;

% beta1, beta2 are the Dirichlet-Laplacian eigenvalues of the two angular
% modes. For Swift-Hohenberg, the corresponding linear eigenvalue is
%   lambda_j = c_param + mu2 - (beta_j - 1)^2.
% Neutrality lambda_j=0 gives mu2_star=(beta_star-1)^2-c_param.
mu2_star = (beta1 - 1)^2 - c_param;
lambda1 = c_param + mu2_star - (beta1 - 1)^2;
lambda2 = c_param + mu2_star - (beta2 - 1)^2;
fprintf('  mu1_star (R_out_star) = %.6f\n', mu1_star);
fprintf('  beta1=%.6f  beta2=%.6f  diff=%.2e\n', beta1, beta2, abs(beta1-beta2));
fprintf('  mu2_star=%.6f  lambda1=%.3e  lambda2=%.3e\n', ...
        mu2_star, lambda1, lambda2);

% L-S reduction at mu1_star, using the EXACT disk radial eigenfunctions
% (Bessel functions of the first kind).
r_ls = linspace(0,mu1_star,N_ls+1)';

% u_j(r) = C_j J_lj(j_lj,kj r/mu1_star), normalized so that
%   2*pi * \int_0^R r*u_j^2 dr = 1.
C1 = 1/(sqrt(pi)*mu1_star*abs(besselj(l1+1,j1)));
C2 = 1/(sqrt(pi)*mu1_star*abs(besselj(l2+1,j2)));

u1_s = C1*besselj(l1,j1*r_ls/mu1_star);
u2_s = C2*besselj(l2,j2*r_ls/mu1_star);

% Fix harmless signs so that the radial functions have positive
% leading values away from the boundary.
if u1_s(round(end/2)) < 0
    u1_s = -u1_s;
    C1 = -C1;
end
if u2_s(round(end/2)) < 0
    u2_s = -u2_s;
    C2 = -C2;
end

% Renormalize (the closed-form C1,C2 above should already give unit L2-norm,
% but we renormalize numerically against the trapezoidal grid used below so
% that alpha40/alpha04/alpha22 are consistent with u1_s,u2_s to machine
% precision on this grid).
n1 = sqrt(2*pi*trapz(r_ls, r_ls .* u1_s.^2));
n2 = sqrt(2*pi*trapz(r_ls, r_ls .* u2_s.^2));
u1_s = u1_s / n1;       u2_s = u2_s / n2;
C1 = C1/n1; C2 = C2/n2;

% Spatial derivative at the outer boundary (r = mu1_star).
u1p = C1*(j1/mu1_star)*besselj_derivative(l1,j1);
u2p = C2*(j2/mu1_star)*besselj_derivative(l2,j2);

% d(beta)/d(mu1) via Hadamard's Formula (strictly negative).
dbeta1_dmu1 = -2 * pi * mu1_star * (u1p)^2;
dbeta2_dmu1 = -2 * pi * mu1_star * (u2p)^2;

% d(lambda)/d(mu1) via chain rule: nu_j = -2*(beta_j-1)*d(beta_j)/d(mu1).
nu1 = -2 * (beta1 - 1) * dbeta1_dmu1;
nu2 = -2 * (beta2 - 1) * dbeta2_dmu1;

% Coefficients in the amplitude equations.
alpha40 = 2*pi*trapz(r_ls,r_ls.*u1_s.^4);
alpha04 = 2*pi*trapz(r_ls,r_ls.*u2_s.^4);
alpha22 = 2*pi*trapz(r_ls,r_ls.*u1_s.^2.*u2_s.^2);

fprintf('  dbeta1/dmu1=%.4f  dbeta2/dmu1=%.4f\n', dbeta1_dmu1, dbeta2_dmu1);
fprintf('  nu1=%.4f  nu2=%.4f\n', nu1, nu2);
fprintf('  alpha40=%.4f  alpha04=%.4f  alpha22=%.4f\n', alpha40, alpha04, alpha22);
if l2==0, M_red=[3*alpha40,3*alpha22;6*alpha22,alpha04];
else,     M_red=[3*alpha40,6*alpha22;6*alpha22,3*alpha04]; end

% -------------------------------------------------------------------------
% Direction in parameter space:
%   (delta1,delta2) = c*(d1,d2),
%   delta1 = mu1-mu1_star,  delta2 = mu2-mu2_star.
% Set d1>0 when the goal is to grow the physical outer radius.
% -------------------------------------------------------------------------
q_dir = [d2 + nu1*d1;
         d2 + nu2*d1];

% Continuation recovery: periodically refresh the true tangent and restart
% locally from the last accepted PDE state after repeated corrector failures.
tangent_refresh_every = 25;      % occasional true-tangent sanity refresh
restart_after_failures = 2;      % local continuation restart trigger
restart_used = false;            % at most one restart before next acceptance
step_growth_easy = 1.50;         % fast recovery after easy correctors
step_growth_normal = 1.20;       % conservative recovery after harder solves

% Optional direction switch: after enough accepted points, re-anchor at the
% current solution and change d2 to the configured new_d2 without moving U.
turn_steps = 1;
turn_step_fraction = 0.25;

% Optional branch-preservation guards. Leave false to follow folds and mode
% decay freely; when true, rejected candidates are retried from the last point.
reject_backward_mu1  = false;   % allow decreasing-mu1 fold/hook segments
reject_mode_collapse = false;   % allow critical Fourier modes to decay freely
reject_norm_collapse = false;   % allow ||U||_inf to decrease freely

% Hard discretization safeguards. These do not steer the branch; they stop
% the run rather than silently accepting an under-resolved projected state.
radial_leak_warn = 1e-6;
radial_leak_stop = 2e-5;

% Automatic radial p-refinement enriches only modes responsible for leakage.
adaptive_radial_resolution = true;
radial_adapt_trigger        = 8e-7;   % begin adapting before the 1e-6 warning
radial_mode_adapt_abs       = 1e-7;   % ignore genuinely tiny modewise leakage
radial_mode_adapt_fraction  = 0.15;   % early-run relative trigger
radial_mode_adapt_cap       = 2.5e-7; % prevent the trigger from becoming too strict later
radial_rank_increment       = 6;      % moderate p-refinement per event
radial_max_refine_modes     = 2;      % change at most two |m|-blocks per retry
radial_basis_cond_max       = 1e6;    % never enrich into an ill-conditioned basis

mu1_backward_tol = 1e-8;

% Used only if reject_mode_collapse = true:
mixed_step_floor = 0.10;   % reject only if >90% disappears in one step

% Used only if reject_norm_collapse = true:
norm_step_floor = 0.65;

if turn_to_d1_only && d2 <= 0
    error('Safe d1-only continuation requires the startup direction to have d2>0.');
end


if d1 <= 0
    error('d1 must be positive for outward domain continuation.');
end
if c_start <= 0
    error('c_start must be positive.');
end
c_final = delta1_final/d1;
if c_final <= c_start
    error('delta1_final must be larger than d1*c_start.');
end

fprintf('Continuation direction: (d1,d2)=(%.6g,%.6g)\n',d1,d2);
fprintf('Ray: (delta1,delta2)=c*(d1,d2), c in [%.4g, %.4g]\n', ...
        c_start,c_final);

% =========================================================================
% 3. FIXED-DOMAIN DISK GRID AND RADIAL SPACES
% =========================================================================
[Ds_mat, sc] = cheb(Nr);

% Map Chebyshev [-1,1] -> sigma [0,1]:
% sigma = (1+s)/2, so d/dsigma = 2*d/ds.
% sc(1)=+1 -> sigma=1 (outer), sc(end)=-1 -> sigma=0 (center).
sigma_nodes = (1+sc)/2;

D1s = 2*Ds_mat;
D2s = D1s^2;

int_s = 2:Nr;
Nint_r = Nr-1;

phi = linspace(0,2*pi,Nphi+1)';
phi(end) = [];

k_all = wavenums(Nphi);

% Start every run from the baseline radial ranks, even if this function is
% called repeatedly in the same MATLAB session.
disk_radial_rank('reset',0,Nr,0);

if run_operator_tests
    disk_operator_tests(mu1_star-R_in,R_in,...
        D1s,D2s,sigma_nodes,Nphi,Nr,k_all);
end

% No artificial Fourier cutoff is used in the Laplacian.  All Fourier
% modes represented by the Nphi-point angular grid are retained.  This is
% important for finite-amplitude nonlinear solutions because cubic terms
% immediately generate higher harmonics (for example cos(3*phi)^3 contains
% the m=9 harmonic).  Origin regularity is handled by the modal radial
% operator and disk_restore_center().

n_dof = Nphi*Nint_r;

%% =========================================================================
% 4. INITIAL L-S MIXED-MODE SEED
% =========================================================================
% Use a small internal c_seed for a robust L-S/Newton startup; c_start remains
% the user-facing continuation scale.
c_seed = min(c_start,1.0e-5);
c = c_seed;

gamma_star = mu1_star - R_in;
gamma = gamma_star + c*d1;
mu2 = mu2_star + c*d2;

if gamma <= 0
    error('The chosen starting point gives gamma <= 0.');
end

delta1_start = c*d1;
delta2_start = c*d2;

rhs_red = c * q_dir;
amps_sq = M_red \ rhs_red;

if any(amps_sq <= 0)
    error(['The specified continuation direction (d1,d2) does not give ', ...
           'positive leading-order mixed-mode amplitudes in the L-S reduction. ', ...
           'The code will not silently modify d2.']);
end

A1_ls = sqrt(amps_sq(1));
A2_ls = sqrt(amps_sq(2));

fprintf('\nInitial L-S seed:\n');
fprintf('  requested c_start=%.6e, internal c_seed=%.6e\n',c_start,c_seed);
fprintf('  delta1=%.6e  delta2=%.6e\n',delta1_start,delta2_start);
fprintf('  mu1=%.9f  mu2=%.9f\n',R_in+gamma,mu2);
fprintf('  A1=%.6e  A2=%.6e\n',A1_ls,A2_ls);

r_sigma = gamma*sigma_nodes + R_in;

% Evaluate the seed eigenfunctions on the current disk radius so both 
% Dirichlet b.c. are respected to spectral accuracy.
C1_seed = 1/(sqrt(pi)*gamma*abs(besselj(l1+1,j1)));
C2_seed = 1/(sqrt(pi)*gamma*abs(besselj(l2+1,j2)));
u1_sigma = C1_seed*besselj(l1,j1*r_sigma/gamma)';
u2_sigma = C2_seed*besselj(l2,j2*r_sigma/gamma)';

if l2 == 0
    U_ls = 2*A1_ls*cos(l1*phi).*u1_sigma + A2_ls*u2_sigma;
else
    U_ls = 2*A1_ls*cos(l1*phi).*u1_sigma ...
           + 2*A2_ls*cos(l2*phi).*u2_sigma;
end

U_ls(:,1) = 0;
U_ls = disk_project_regular(U_ls,D1s,D2s,sigma_nodes,k_all);
U_ls = disk_restore_center(U_ls,D1s,k_all);

% The L-S seed need not satisfy Delta u=0 exactly after interpolation; the
% full nonlinear solve will enforce it (and disk_restore_center will fix up
% the center column during the first Newton iterations).
[Lu_ls,~,~,~,~] = laplacian_action(U_ls,gamma,R_in,D1s,D2s,...
                                    sigma_nodes,Nphi);

fprintf('  Seed max|U| = %.6e\n',max(abs(U_ls(:))));
fprintf('  Seed max|Delta U| at outer boundary = %.6e\n', ...
        max(abs(Lu_ls(:,1))));

% Report the actual nonlinear seed residual.
F_seed = residual_fixed(U_ls,mu2,omega,gamma,R_in,c_param,...
                        D1s,D2s,sigma_nodes,Nphi);
F_seed_int = F_seed(:,int_s);
fprintf('  Seed ||F||inf on interior = %.6e\n',norm(F_seed_int(:),inf));

%% =========================================================================
% 5. INTERIOR AREA QUADRATURE
% =========================================================================
quad_weights = make_quad_weights(gamma,R_in,sigma_nodes,...
                                 int_s,Nphi);

%% =========================================================================
% 6. BORDERED NEWTON CORRECTION OF THE L-S SEED
% =========================================================================
fprintf('\n=== Initial mixed-mode Newton solve ===\n');

[U,gamma,mu2,omega,c,conv] = initial_mixed_mode_newton( ...
    U_ls,c,omega,mu1_star,mu2_star,d1,d2,R_in,c_param,...
    Nr,Nphi,int_s,Nint_r,n_dof,D1s,D2s,sigma_nodes,k_all,...
    quad_weights,gmres_tol,max_newton,branch_newton_tol,scale);

if ~conv
    error(['Initial mixed-mode solve failed. The L-S seed or chosen ', ...
           'direction is not sufficiently close to the nonlinear branch.']);
end

fprintf('  Initial mixed-mode solve converged:\n');
fprintf('    c=%.9e  delta1=%.9e  delta2=%.9e\n', ...
        c,c*d1,c*d2);
fprintf('    mu1=%.9f  mu2=%.9f  omega=%.3e  ||U||inf=%.6e\n', ...
        R_in+gamma,mu2,omega,max(abs(U(:))));

%% =========================================================================
% 7. INITIAL BRANCH TANGENT
% =========================================================================
[tang_U,tang_omega,tang_c] = compute_initial_tangent( ...
    U,c,omega,mu2,mu1_star,d1,d2,R_in,c_param,...
    Nr,Nphi,int_s,Nint_r,n_dof,D1s,D2s,sigma_nodes,k_all,...
    quad_weights,gmres_tol,scale);

fprintf('  Initial normalized tangent: dc/ds=%.6e, dmu1/ds=%.6e\n', ...
        tang_c,d1*tang_c);

% Active affine continuation base:
%   mu1 = cont_mu1_base + c*d1,
%   mu2 = cont_mu2_base + c*d2.
cont_mu1_base = mu1_star;
cont_mu2_base = mu2_star;
turn_index = 0;
last_turn_accept_count = -1;

% Critical-mode sizes are computed only if the corresponding safety guard
% is actually enabled; otherwise avoid two unnecessary FFT diagnostics per step.
if reject_mode_collapse
    mode1_prev = critical_fourier_mode_norm(U,l1,int_s,quad_weights);
    mode2_prev = critical_fourier_mode_norm(U,l2,int_s,quad_weights);
    fprintf('  Mixed-mode guards: mode %d size=%.3e, mode %d size=%.3e\n', ...
            l1,mode1_prev,l2,mode2_prev);
else
    mode1_prev = NaN; mode2_prev = NaN;
    fprintf('  Mixed-mode collapse guard: OFF\n');
end
normU_prev = max(abs(U(:)));

%% =========================================================================
% 8. PSEUDO-ARCLENGTH CONTINUATION
% =========================================================================
fprintf('\n=== Pseudo-arclength continuation ===\n');

branch_gamma = gamma;
branch_mu2   = mu2;
branch_normU = max(abs(U(:)));
branch_Us    = {U};

last_phys_inf = NaN;
last_leak_inf = NaN;
last_ang_tail = NaN;

step_count = 0;
arc_step = c_step;
consecutive_failures = 0;
restart_used = false;
accepted_count = 0;
phys_inf_new = 0;

%% =========================================================================
while gamma < gamma_star + delta1_final && step_count < max_step
    step_count = step_count + 1;

    fprintf('\n--- Continuation step %d ---\n',step_count);

    % SAFE DIRECTION ROTATION: (d1,d2) -> (d1,0).
    % Rotate only after an accepted point, and re-anchor first.
    if (turn_to_d1_only ||turn_to_d2_only) ...
            && (accepted_count >= switch_after_accepted || phys_inf_new > phys_tol) ...
            && turn_index < turn_steps ...
            && accepted_count > last_turn_accept_count

        turn_index = turn_index + 1;
        last_turn_accept_count = accepted_count;

        % Re-anchor at the current accepted physical solution.
        cont_mu1_base = R_in + gamma;
        cont_mu2_base = mu2;
        c = 0;
        % Apply the configured post-switch direction.
        if turn_to_d1_only
            d2 = new_d2;
        else
            d1 = 0;
            d2 = 1;
        end

        fprintf(['  Re-anchored at mu1=%.9f, mu2=%.9f; ', ...
                 'new direction (d1,d2)=(%.6g,%.6g).\n'], ...
                 cont_mu1_base,cont_mu2_base,d1,d2);

        % Direction changed, so recompute the true tangent at the SAME state.
        [tU_turn,to_turn,tc_turn,tok_turn,tlin_turn] = compute_true_tangent( ...
            U,c,omega,mu2,cont_mu1_base,cont_mu2_base,d1,d2,R_in,c_param,...
            Nr,Nphi,int_s,Nint_r,n_dof,D1s,D2s,sigma_nodes,k_all,...
            quad_weights,gmres_tol,scale,tang_U,tang_c);

        if ~tok_turn
            error(['True tangent solve failed while changing continuation direction. ', ...
                   'The accepted PDE state has not been changed.']);
        end

        tang_U = tU_turn;
        tang_omega = to_turn;
        tang_c = tc_turn;

        % Correct the orientation after the parameter space turn if necessary.
        if turn_to_d1_only
            if (sign(turn_to_d1_positive) == 1 && d1*tang_c < 0) ...
                    || (sign(turn_to_d1_positive) == -1 && d1*tang_c > 0)
                tang_U = -tang_U;
                tang_omega = -tang_omega;
                tang_c = -tang_c;
            end
        else
            if d2*tang_c < 0
                tang_U = -tang_U;
                tang_omega = -tang_omega;
                tang_c = -tang_c;
            end
        end

        arc_step = min(arc_step,max(turn_step_fraction*c_step,arc_stop_thres));

        fprintf('  Turn tangent: dc/ds=%.3e (linear residual %.2e).\n', ...
                tang_c,tlin_turn);
        if turn_to_d1_only
            if d2 == 0
                fprintf('  d2=0 reached: mu2 is now frozen at %.9f.\n',cont_mu2_base);
            else
                fprintf('  Direction switch complete: d2=%.6g.\n',d2);
            end
        else
            fprintf('  d1=0 reached: mu1 is now frozen at %.9f.\n',cont_mu1_base);
        end
    end

    safety_reject = false;

    % Predictor.
    U_pred = U;
    U_pred(:,int_s) = U(:,int_s) ...
        + arc_step*reshape(tang_U,Nphi,Nint_r);
    c_pred = c + arc_step*tang_c;

    if cont_mu1_base - R_in + c_pred*d1 <= 0
        fprintf('  Predictor leaves physical gamma>0. Halving step.\n');
        arc_step = arc_step/2;
        if arc_step < arc_stop_thres, break; end
        step_count = step_count - 1;
        continue;
    end

    [U_new,gamma_new,mu2_new,omega_new,c_new,conv,lin_rel_max, ...
        phys_inf_new,leak_inf_new,ang_tail_new,mode_leak_new] = continuation_corrector( ...
        U_pred,c_pred,omega,cont_mu1_base,cont_mu2_base,d1,d2,...
        R_in,c_param,Nr,Nphi,int_s,Nint_r,n_dof,...
        D1s,D2s,sigma_nodes,k_all,quad_weights,...
        U,c,tang_U,tang_c,arc_step,...
        gmres_tol,max_newton,newton_tol,max_newton_tol,scale);

    % Reject branch loss/backward jumps before updating the accepted state.
    if conv
        % If the converged projected solve has excessive physical radial leak,
        % enrich the responsible modal spaces and retry this same step.
        if adaptive_radial_resolution && isfinite(leak_inf_new) ...
                && leak_inf_new > radial_adapt_trigger

            [did_refine,refined_modes,old_ranks,new_ranks,refined_leaks] = ...
                adapt_disk_radial_ranks( ...
                    mode_leak_new,leak_inf_new,Nr,sigma_nodes, ...
                    radial_mode_adapt_abs,radial_mode_adapt_fraction, ...
                    radial_mode_adapt_cap,radial_rank_increment, ...
                    radial_max_refine_modes,radial_rank_max, ...
                    radial_basis_cond_max);

            if did_refine
                fprintf('  ADAPTIVE RADIAL REFINEMENT:\n');
                for rr = 1:numel(refined_modes)
                    fprintf('    |m|=%d: Kreg %d -> %d  (mode leak %.3e)\n', ...
                        refined_modes(rr),old_ranks(rr),new_ranks(rr), ...
                        refined_leaks(rr));
                end
                fprintf(['  Retrying this continuation step with the enriched ', ...
                         'Fourier-Bessel space.\n']);

                % Do not count this as a Newton/continuation failure and do
                % not shrink the arclength.  The modal operator/projector
                % caches and the block preconditioner are rank-aware, so only
                % the modes whose K_m changed are rebuilt.
                step_count = step_count - 1;
                if isfinite(last_phys_inf)
                    phys_inf_new = last_phys_inf;
                else
                    phys_inf_new = 0;
                end
                continue;
            end
        end

        newton_tol = max(newton_tol_base, newton_tol * recover_mult);
        fprintf('  Converged. Newton tolerance is now %.4e.\n',newton_tol);
        if leak_inf_new > radial_leak_warn
            fprintf('  RADIAL RESOLUTION WARNING: leak=%.3e (warn %.1e).\n', ...
                    leak_inf_new,radial_leak_warn);
        end
        if ~isfinite(leak_inf_new) || leak_inf_new > radial_leak_stop
            fprintf(['  RADIAL RESOLUTION LIMIT: leak=%.3e > %.1e. ', ...
                     'Stopping at the last trustworthy accepted point.\n'], ...
                    leak_inf_new,radial_leak_stop);
            break;
        end
        if ~isfinite(ang_tail_new) || ang_tail_new > angular_tail_stop
            fprintf(['  ANGULAR RESOLUTION LIMIT: tail=%.3e > %.1e. ', ...
                     'Stopping at the last trustworthy accepted point.\n'], ...
                    ang_tail_new,angular_tail_stop);
            break;
        end

        normU_new = max(abs(U_new(:)));

        mu1_now = R_in + gamma;
        mu1_trial = R_in + gamma_new;

        bad_mu1 = reject_backward_mu1 && ...
                  (mu1_trial < mu1_now - mu1_backward_tol);

        if reject_mode_collapse
            quad_weights_new = make_quad_weights(gamma_new,R_in,sigma_nodes,int_s,Nphi);
            mode1_new = critical_fourier_mode_norm(U_new,l1,int_s,quad_weights_new);
            mode2_new = critical_fourier_mode_norm(U_new,l2,int_s,quad_weights_new);
            % Do not impose a fixed floor relative to the initial mixed state:
            % only reject an abrupt one-step collapse.
            bad_mode1 = mode1_new < mixed_step_floor*mode1_prev;
            bad_mode2 = mode2_new < mixed_step_floor*mode2_prev;
        else
            mode1_new = NaN; mode2_new = NaN;
            bad_mode1 = false; bad_mode2 = false;
        end

        bad_norm = reject_norm_collapse && ...
                   (normU_new < norm_step_floor*normU_prev);

        if bad_mu1 || bad_mode1 || bad_mode2 || bad_norm
            safety_reject = true;
            conv = false;
            fprintf('  SAFETY REJECT:');
            if bad_mu1
                fprintf(' backward mu1 (%.9f -> %.9f);',mu1_now,mu1_trial);
            end
            if bad_mode1
                fprintf(' mode %d collapsed (%.3e -> %.3e);', ...
                        l1,mode1_prev,mode1_new);
            end
            if bad_mode2
                fprintf(' mode %d collapsed (%.3e -> %.3e);', ...
                        l2,mode2_prev,mode2_new);
            end
            if bad_norm
                fprintf(' ||U||inf collapsed (%.3e -> %.3e);', ...
                        normU_prev,normU_new);
            end
            fprintf(' retrying from last accepted mixed-mode point.\n');
        end
    end

    if ~conv
        consecutive_failures = consecutive_failures + 1;
        fprintf('  Corrector did not converge (failure %d).\n',consecutive_failures);

        % After repeated failures, refresh the tangent at the last accepted state
        % and retry with a reduced step; this is not a branch switch.
        if consecutive_failures >= restart_after_failures && ~restart_used
            fprintf('  Local restart from last accepted point: recomputing true tangent.\n');
            [tU_r,to_r,tc_r,tok_r,tlin_r] = compute_true_tangent( ...
                U,c,omega,mu2,cont_mu1_base,cont_mu2_base,d1,d2,R_in,c_param,...
                Nr,Nphi,int_s,Nint_r,n_dof,D1s,D2s,sigma_nodes,k_all,...
                quad_weights,gmres_tol,scale,tang_U,tang_c);
            if tok_r
                tang_U = tU_r; tang_omega = to_r; tang_c = tc_r;
                fprintf('  Restart tangent accepted: dc/ds=%.3e (linear residual %.2e).\n',...
                        tang_c,tlin_r);
            else
                fprintf('  Restart tangent solve degraded; keeping current tangent.\n');
            end
            restart_used = true;
        end

        if safety_reject
            arc_step = arc_step*step_penalty;
            fprintf('  Safety rejection: reducing ds to %.4e.\n',arc_step);
        elseif newton_tol < max_newton_tol
            newton_tol = min(newton_tol * ramp_mult, max_newton_tol);
            fprintf('  Newton tolerance increased to %.4e.\n',newton_tol);
        else
            arc_step = arc_step*step_penalty;
            fprintf('  Retrying from same accepted PDE solution with ds=%.4e.\n',arc_step);
        end

        if arc_step < arc_stop_thres
            fprintf('  Minimum continuation step reached; terminating at last converged point.\n');
            break;
        end

        step_count = step_count - 1;
        continue;
    end

    % Backward mu1 candidates have already been rejected above when
    % reject_backward_mu1=true.

    fprintf('  Converged: c=%.8f  mu1=%.6f  mu2=%.6f  ||U||inf=%.4e  omega=%.3e\n', ...
            c_new,R_in+gamma_new,mu2_new,max(abs(U_new(:))),omega_new);
    % These diagnostics reuse Fphys/Fproj/Ureg from the final Newton residual
    % evaluation, so printing them adds no extra PDE residual evaluation.
    fprintf('  Accuracy: ||Fphys||inf=%.2e  radial-leak=%.2e  angular-tail=%.2e\n', ...
            phys_inf_new,leak_inf_new,ang_tail_new);

    U_old = U; c_old = c; omega_old = omega;
    U = U_new; c = c_new; gamma = gamma_new; mu2 = mu2_new; omega = omega_new;
    quad_weights = make_quad_weights(gamma,R_in,sigma_nodes,int_s,Nphi);

    % Standard pseudo-arclength update: use the normalized secant between
    % consecutive converged points.  This is cheap and avoids one extra large
    % bordered GMRES solve after every accepted continuation step.
    old_tang_c = tang_c;
    dU_sec = U(:,int_s)-U_old(:,int_s);
    dc_sec = c-c_old;
    domega_sec = omega-omega_old;
    sec_norm = sqrt(sum(dU_sec(:).^2 .* quad_weights) + dc_sec^2);
    if sec_norm <= 0 || ~isfinite(sec_norm)
        error('Degenerate secant after an accepted continuation point.');
    end
    tU_sec = dU_sec(:)/sec_norm;
    tc_sec = dc_sec/sec_norm;
    to_sec = domega_sec/sec_norm;

    % Keep the orientation consistent with the previous tangent.
    orient = sum(tU_sec.*tang_U.*quad_weights) + tc_sec*tang_c;
    if orient < 0
        tU_sec = -tU_sec; tc_sec = -tc_sec; to_sec = -to_sec;
    end
    tang_U = tU_sec; tang_c = tc_sec; tang_omega = to_sec;

    fold_crossed = (old_tang_c*tang_c < 0);
    refresh_now = fold_crossed || mod(step_count,tangent_refresh_every)==0;
    if refresh_now
        [tU_r,to_r,tc_r,tok_r,tlin_r] = compute_true_tangent( ...
            U,c,omega,mu2,cont_mu1_base,cont_mu2_base,d1,d2,R_in,c_param,...
            Nr,Nphi,int_s,Nint_r,n_dof,D1s,D2s,sigma_nodes,k_all,...
            quad_weights,gmres_tol,scale,tang_U,tang_c);
        if tok_r
            tang_U=tU_r; tang_omega=to_r; tang_c=tc_r;
            fprintf('  True tangent refresh: dc/ds=%.3e (linear residual %.2e).\n',...
                    tang_c,tlin_r);
        else
            fprintf('  True tangent refresh degraded; keeping secant tangent.\n');
        end
    else
        fprintf('  Secant tangent: dc/ds=%.3e.\n',tang_c);
    end
    branch_gamma(end+1)  = gamma;
    branch_mu2(end+1)    = mu2;
    branch_normU(end+1)  = max(abs(U(:)));
    branch_Us{end+1}     = U;

    if reject_mode_collapse
        mode1_prev = critical_fourier_mode_norm(U,l1,int_s,quad_weights);
        mode2_prev = critical_fourier_mode_norm(U,l2,int_s,quad_weights);
    end
    normU_prev = max(abs(U(:)));
    accepted_count = accepted_count + 1;
    last_phys_inf = phys_inf_new;
    last_leak_inf = leak_inf_new;
    last_ang_tail = ang_tail_new;

    consecutive_failures = 0;
    restart_used = false;

    % Recover rapidly from a previously reduced step after an easy corrector.
    if arc_step < c_step
        if lin_rel_max < 1e-2
            growth = step_growth_easy;
        else
            growth = step_growth_normal;
        end
        arc_step = min(growth*arc_step,c_step);
    end
end


fprintf('\nContinuation finished after %d accepted points.\n',length(branch_gamma));
fprintf('Final point: mu1=%.9f, mu2=%.9f, ||U||inf=%.6e\n', ...
        R_in+gamma,mu2,max(abs(U(:))));
if isfinite(last_phys_inf)
    fprintf(['Final accuracy: ||Fphys||inf=%.2e  radial-leak=%.2e  ', ...
             'angular-tail=%.2e\n'],last_phys_inf,last_leak_inf,last_ang_tail);
end
%% =========================================================================
% 9. Save Generated Data
% =========================================================================

if save_data
    save('generated_data.mat','-v7.3');
end

end  % main


% =========================================================================
%  SIZE OF ONE CRITICAL FOURIER COMPONENT
% =========================================================================
function val = critical_fourier_mode_norm(U,m,int_s,quad_weights)
% Measure the size of one angular Fourier component in physical space, 
% using the area weights rather than the raw magnitude of an FFT coefficient.
% Returns the weighted L2 size of Fourier component +m/-m.

Nphi = size(U,1);
Ui = U(:,int_s);
F = fft(Ui,[],1);
Fk = zeros(size(F));

if m == 0
    Fk(1,:) = F(1,:);
else
    if m >= Nphi/2
        error('Critical Fourier mode m=%d is not resolved by Nphi=%d.',m,Nphi);
    end
    Fk(m+1,:) = F(m+1,:);
    Fk(Nphi-m+1,:) = F(Nphi-m+1,:);
end

Um = real(ifft(Fk,[],1));
val = sqrt(sum(Um(:).^2 .* quad_weights));
end


% =========================================================================
%  DISK MODAL LAPLACIAN ACTION (angular via FFT, radial via modal operator)
% =========================================================================
function [Lu,Us,Uss,Up,Upp] = laplacian_action( ...
    U,gamma,R_in,D1s,D2s,sigma_nodes,Nphi)
% Apply the physical disk Laplacian through Fourier--Bessel modal 
% matrices and compute angular derivatives mode-by-mode.

% The center (column Nr+1) is not a PDE unknown; regularity at r=0 is
% handled mode-by-mode inside disk_modal_laplacian_unscaled(). Only the
% positive-radius columns 1:Nr are differentiated.
Nr = length(sigma_nodes)-1;

Us = zeros(size(U));
Uss = zeros(size(U));

k = wavenums(Nphi);
Fu = fft(U(:,1:Nr),[],1);

% Apply the exact Fourier-truncated modal Laplacian.  No artificial
% mode projection is performed here: the nonlinear solution is allowed to
% generate every Fourier harmonic represented on the angular grid.
Fout = zeros(size(Fu));

for mi = 1:Nphi
    m = abs(k(mi));
    Lm = disk_modal_laplacian_unscaled(m,D1s,D2s,sigma_nodes);
    Fout(mi,:) = (Lm*Fu(mi,:).').'/gamma^2;
end

Lu = zeros(size(U));
Lu(:,1:Nr) = real(ifft(Fout,[],1));

% Delta u (Delta u = 0 not a b.c. at the center) is a smooth disk function, 
% so its center value must be reconstructed from its positive-radius values 
% before the second Laplacian is applied.
Lu = disk_restore_center(Lu,D1s,k);

% Angular derivatives are evaluated from the original Fourier coefficients.
% They are computed from the full represented Fourier spectrum.
Up = zeros(size(U));
Upp = zeros(size(U));
k1 = k; k1(Nphi/2+1) = 0;  % real FFT Nyquist coefficient has zero first derivative
Up(:,1:Nr) = real(ifft((1i*k1).*Fu,[],1));
Upp(:,1:Nr) = real(ifft((-k.^2).*Fu,[],1));

% Us and Uss are retained in the output for interface compatibility; they
% are not used by the Swift-Hohenberg residual below.
Us(:,1:Nr) = 0;
Uss(:,1:Nr) = 0;

end


% =========================================================================
%  RESIDUAL
% =========================================================================
function [R,Up,Fphys,Fproj,Ureg] = residual_fixed( ...
    U,mu2,omega,gamma,R_in,c_param,D1s,D2s,sigma_nodes,Nphi)
% Evaluate the actual nonlinear algebraic equation being solved, 
% together with the unprojected physical equation needed for diagnostics.

% Solve R(U)=P F(PU)+(I-P)U. This keeps the PDE and complement constraint
% on the same regular modal space and removes artificial unresolved null modes.

Ureg = disk_project_regular(U,D1s,D2s,sigma_nodes,wavenums(Nphi));
Ureg(:,1) = 0;
Ureg = disk_restore_center(Ureg,D1s,wavenums(Nphi));

[Lu,~,~,Up,~] = laplacian_action( ...
    Ureg,gamma,R_in,D1s,D2s,sigma_nodes,Nphi);

% b.c. Delta u = 0.
Lu(:,1) = 0;

LLu = laplacian_action( ...
    Lu,gamma,R_in,D1s,D2s,sigma_nodes,Nphi);

Fphys = -LLu - 2*Lu - Ureg + (c_param+mu2)*Ureg ...
        - Ureg.^3 + omega*Up;

% Project the physical equation back onto the same resolved radial space.
Fproj = disk_project_regular(Fphys,D1s,D2s,sigma_nodes,wavenums(Nphi));

% Identity constraint on the unresolved nodal complement.
Ucomp = U - Ureg;
R = Fproj + Ucomp;

R(:,1) = 0;
R(:,end) = 0;

end


% =========================================================================
%  ANALYTICAL JACOBIAN ACTION dF/dU * dU
% =========================================================================
function JdU = jacobian_action( ...
    dU,U,mu2,omega,gamma,R_in,c_param,D1s,D2s,sigma_nodes,Nphi)
% Compute the directional derivative of residual_fixed with respect to the 
% state U, without assembling an n times n Jacobian.

k_all = wavenums(Nphi);

Ureg = disk_project_regular(U,D1s,D2s,sigma_nodes,k_all);
Ureg(:,1) = 0;
Ureg = disk_restore_center(Ureg,D1s,k_all);

dUreg = disk_project_regular(dU,D1s,D2s,sigma_nodes,k_all);
dUreg(:,1) = 0;
dUreg = disk_restore_center(dUreg,D1s,k_all);

[dLu,~,~,dUp,~] = laplacian_action( ...
    dUreg,gamma,R_in,D1s,D2s,sigma_nodes,Nphi);

dLu(:,1) = 0;

dLLu = laplacian_action( ...
    dLu,gamma,R_in,D1s,D2s,sigma_nodes,Nphi);

Jphys = -dLLu - 2*dLu ...
        - dUreg + (c_param+mu2)*dUreg ...
        - 3*(Ureg.^2).*dUreg + omega*dUp;

Jproj = disk_project_regular(Jphys,D1s,D2s,sigma_nodes,k_all);

% Derivative of the complement constraint (I-P)U.
dUcomp = dU - dUreg;
JdU = Jproj + dUcomp;

JdU(:,1) = 0;
JdU(:,end) = 0;

end


% =========================================================================
%  dF/dgamma (analytic on the fixed sigma-domain)
% =========================================================================
function dFdg_int = get_dFdg( ...
    U,mu2,omega,gamma,R_in,c_param,D1s,D2s,sigma_nodes,Nphi,int_s)
% Purpose: Differentiate the residual with respect to gamma at fixed nodal state and fixed modal ranks.

% On the fixed sigma-grid, the disk Laplacian scales exactly like gamma^-2.
% Therefore, the clamped double-Laplacian scales like gamma^-4.
% The radial projector and the complement constraint do not depend on gamma, so
%
%   d/dgamma[-Delta^2 U - 2 Delta U] = (4/gamma) (Delta^2 U + Delta U).
%
% Using this exact derivative removes two full residual evaluations from
% every tangent/Newton parameter derivative and avoids finite-difference
% cancellation near folds.

k_all = wavenums(Nphi);
Ureg = disk_project_regular(U,D1s,D2s,sigma_nodes,k_all);
Ureg(:,1) = 0;
Ureg = disk_restore_center(Ureg,D1s,k_all);

[Lu,~,~,~,~] = laplacian_action( ...
    Ureg,gamma,R_in,D1s,D2s,sigma_nodes,Nphi);

% Same boundary treatment as residual_fixed.
Lu(:,1) = 0;

LLu = laplacian_action( ...
    Lu,gamma,R_in,D1s,D2s,sigma_nodes,Nphi);

dFphys_dg = (4/gamma) * (LLu + Lu);
dFdg_full = disk_project_regular( ...
    dFphys_dg,D1s,D2s,sigma_nodes,k_all);

dFdg_int = dFdg_full(:,int_s);

end


% =========================================================================
%  INITIAL MIXED-MODE NEWTON
% =========================================================================
function [U,gamma,mu2,omega,c,conv] = initial_mixed_mode_newton( ...
    U,c,omega,mu1_star,mu2_star,d1,d2,R_in,c_param,...
    Nr,Nphi,int_s,Nint_r,n_dof,D1s,D2s,sigma_nodes,k_all,...
    quad_weights,gmres_tol,max_newton,newton_tol,scale)
% Purpose: Corrects the L-S seed using phase and amplitude borders.

conv = false;

% Fixed reference for the initial mixed-mode conditions.
U_ref = U;

% Pin the non-axisymmetric part of the L-S seed so Newton cannot collapse
% onto a pure radial branch when one critical mode is axisymmetric.
U_amp_ref = U_ref - mean(U_ref,1);
Uamp_int = U_amp_ref(:,int_s);
target_amp = sum(Uamp_int(:).^2 .* quad_weights);

if target_amp < 1e-18
    error(['The non-axisymmetric L-S amplitude target is numerically zero. ', ...
           'A mixed branch cannot be pinned with this seed.']);
end

% Phase direction.  Because the non-axisymmetric component is now pinned,
% this direction remains nonzero on the desired mixed branch.
dphi_ref = phase_derivative(U_ref,k_all);
phase_dir = dphi_ref(:,int_s);
phase_dir = phase_dir(:);
phase_norm = sum(phase_dir.^2 .* quad_weights);
if phase_norm < 1e-14
    error('Phase direction is numerically zero in initial mixed-mode solve.');
end
w_phase = phase_dir .* quad_weights / phase_norm;

% Damped Newton is used ONLY in this initial mixed-mode startup solve.
% The line search below only accepts a step that reduces the full bordered residual.
max_backtrack = 10;

for iter = 1:max_newton

    gamma = mu1_star - R_in + c*d1;
    mu2 = mu2_star + c*d2;

    if gamma <= 0
        fprintf('  Startup Newton reached gamma<=0.\n');
        break;
    end

    [F_full,Up] = residual_fixed( ...
        U,mu2,omega,gamma,R_in,c_param,...
        D1s,D2s,sigma_nodes,Nphi);

    F_int = F_full(:,int_s);
    F_vec = F_int(:);
    diff_U = U(:,int_s)-U_ref(:,int_s);
    phase_val = sum(diff_U(:).*w_phase);

    % Pin the non-axisymmetric component, not the full mixed seed.
    amp_val = sum(reshape(U(:,int_s),[],1) .* ...
                  reshape(U_amp_ref(:,int_s),[],1) .* quad_weights) ...
              / target_amp - 1;

    errF = norm(F_vec,inf);
    merit0 = augmented_measure(F_vec,scale*phase_val,amp_val);

    fprintf('  iter %2d: ||F||=%.3e |phase|=%.3e |amp_nonax|=%.3e c=%.8f\n',...
            iter,errF,abs(phase_val),abs(amp_val),c);

    if errF < newton_tol && abs(phase_val) < newton_tol ...
            && abs(amp_val) < newton_tol
        conv = true;
        break;
    end

    dFdg = get_dFdg(U,mu2,omega,gamma,R_in,c_param,...
                    D1s,D2s,sigma_nodes,Nphi,int_s);
    Ureg_param = disk_project_regular(U,D1s,D2s,sigma_nodes,k_all);
    dFdc = d1*dFdg + d2*Ureg_param(:,int_s);
    dFdomega = Up(:,int_s);

    [Lb,Ub,Pb] = build_blocks_gamma( ...
        U,mu2,gamma,R_in,c_param,D1s,D2s,sigma_nodes,...
        int_s,Nint_r,Nphi,k_all);
    P_inv_sub = @(v) apply_block_prec(v,Lb,Ub,Pb,Nphi,Nint_r);

    rhs_aug = -[F_vec; scale*phase_val; amp_val];
    Jv_fun = @(w) initial_mixed_mode_matvec( ...
        w,U,mu2,omega,gamma,R_in,c_param,...
        D1s,D2s,sigma_nodes,Nphi,Nr,int_s,...
        dFdomega(:),dFdc(:),w_phase,U_amp_ref,...
        quad_weights,target_amp,scale);

    % Precondition the full bordered system using the Fourier-block PDE inverse
    % and the exact 2x2 Schur complement for the phase/amplitude constraints.
    Bborder = [dFdomega(:), dFdc(:)];
    amp_row_vec = reshape(U_amp_ref(:,int_s),[],1).*quad_weights/target_amp;
    Cborder = [scale*w_phase.'; amp_row_vec.'];
    Dborder = zeros(2,2);
    BP = zeros(n_dof,2);
    BP(:,1) = P_inv_sub(Bborder(:,1));
    BP(:,2) = P_inv_sub(Bborder(:,2));
    Sborder = Dborder - Cborder*BP;
    Sborder = regularize_small_schur(Sborder);
    Paug = @(v) bordered_schur_prec(v,P_inv_sub,BP,Cborder,Sborder,n_dof);

    % Right-preconditioned solve of the ORIGINAL bordered Newton equation.
    [y,flag,relres] = gmres( ...
        @(y) Jv_fun(Paug(y)), ...
        rhs_aug, ...
        60,gmres_tol,8);
    dw = Paug(y);

    % Since the Krylov solve is now right-preconditioned, relres already
    % corresponds to the original bordered equations.  We still recompute it
    % explicitly as a consistency check.
    lin_den = max(norm(rhs_aug,inf),eps);
    lin_rel = norm(Jv_fun(dw)-rhs_aug,inf)/lin_den;
    fprintf('    GMRES: flag=%d relres=%.2e  actual-linear-relres=%.2e\n',...
            flag,relres,lin_rel);

    if ~all(isfinite(dw)) || ~isfinite(lin_rel) || lin_rel > 2e-1
        fprintf('    Newton linear solve is not usable; stopping mixed-mode startup solve.\n');
        break;
    end

    % ---------------------------------------------------------------------
    % Never accept a Newton step that makes the bordered nonlinear residual larger.
    % ---------------------------------------------------------------------
    accepted = false;
    alpha = 1;
    for bt = 0:max_backtrack
        U_trial = U;
        U_trial(:,int_s) = U(:,int_s) ...
            + alpha*reshape(dw(1:n_dof),Nphi,Nint_r);
        U_trial(:,1) = 0;
        U_trial = disk_restore_center(U_trial,D1s,k_all);
        omega_trial = omega + alpha*real(dw(n_dof+1));
        c_trial = c + alpha*real(dw(n_dof+2));
        gamma_trial = mu1_star - R_in + c_trial*d1;

        if gamma_trial <= 0
            alpha = alpha/2;
            continue;
        end
        mu2_trial = mu2_star + c_trial*d2;

        F_trial_full = residual_fixed( ...
            U_trial,mu2_trial,omega_trial,gamma_trial,R_in,c_param,...
            D1s,D2s,sigma_nodes,Nphi);
        F_trial = F_trial_full(:,int_s); F_trial = F_trial(:);
        diff_trial = U_trial(:,int_s)-U_ref(:,int_s);
        phase_trial = sum(diff_trial(:).*w_phase);
        amp_trial = sum(reshape(U_trial(:,int_s),[],1) .* ...
                        reshape(U_amp_ref(:,int_s),[],1) .* quad_weights) ...
                    / target_amp - 1;
        merit_trial = augmented_measure(F_trial,scale*phase_trial,amp_trial);

        if isfinite(merit_trial) && merit_trial < merit0
            U = U_trial;
            omega = omega_trial;
            c = c_trial;
            accepted = true;
            if alpha < 1
                fprintf('    damped Newton step accepted with alpha=%.3e\n',alpha);
            end
            break;
        end
        alpha = alpha/2;
    end

    if ~accepted
        fprintf('    No residual-decreasing Newton step found; stopping mixed-mode startup solve.\n');
        break;
    end
end

gamma = mu1_star - R_in + c*d1;
mu2 = mu2_star + c*d2;

% A genuinely non-axisymmetric steady solution must have omega=0 up to numerical error.
% A large omega is a useful diagnostic that the phase border has become degenerate.
if conv
    nonax = U - mean(U,1);
    nonax_ratio = norm(nonax(:,int_s),'fro')/max(norm(U(:,int_s),'fro'),eps);
    fprintf('  Mixed-mode diagnostic: non-axisymmetric fraction=%.3e, omega=%.3e\n',...
            nonax_ratio,omega);
    if nonax_ratio < 1e-5
        warning('Converged point is effectively axisymmetric; rejecting startup point.');
        conv = false;
    end
    if abs(omega) > 1e-5
        warning(['Converged startup point has |omega|=%.3e. ', ...
                 'This should be near zero for a non-axisymmetric steady SH state.'],abs(omega));
    end
end

end


% =========================================================================
%  Branch-switching bordered matvec
% =========================================================================
function Jv = initial_mixed_mode_matvec( ...
    w,U,mu2,omega,gamma,R_in,c_param,...
    D1s,D2s,sigma_nodes,Nphi,Nr,int_s,...
    dFdomega,dFdc,w_phase,U_amp_ref,quad_weights,target_amp,scale)
% Purpose: Applies the bordered Jacobian for the startup Newton solve.

Nint_r = length(int_s);
n_dof = Nphi*Nint_r;

dU_int = w(1:n_dof);
domega = real(w(n_dof+1));
dc = real(w(n_dof+2));

dU_full = zeros(Nphi,Nr+1);
dU_full(:,int_s) = reshape(dU_int,Nphi,Nint_r);

JdU_full = jacobian_action( ...
    dU_full,U,mu2,omega,gamma,R_in,c_param,...
    D1s,D2s,sigma_nodes,Nphi);

Jpde = JdU_full(:,int_s);
Jpde = Jpde(:) + domega*dFdomega + dc*dFdc;

phase_row = scale*sum(dU_int.*w_phase);

amp_row = sum(dU_int.*reshape(U_amp_ref(:,int_s),[],1).*quad_weights) ...
          / target_amp;

Jv = [Jpde;phase_row;amp_row];

end


% =========================================================================
%  INITIAL TANGENT
% =========================================================================
function [tang_U,tang_omega,tang_c] = compute_initial_tangent( ...
    U,c,omega,mu2,mu1_star,d1,d2,R_in,c_param,...
    Nr,Nphi,int_s,Nint_r,n_dof,D1s,D2s,sigma_nodes,k_all,...
    quad_weights,gmres_tol,scale)
% Purpose: Computes and normalizes the initial branch tangent.

gamma = mu1_star - R_in + c*d1;

[F_full,Up] = residual_fixed( ...
    U,mu2,omega,gamma,R_in,c_param,D1s,D2s,sigma_nodes,Nphi);

F_int = F_full(:,int_s);
F_vec = F_int(:); %#ok<NASGU>

dFdg = get_dFdg( ...
    U,mu2,omega,gamma,R_in,c_param,...
    D1s,D2s,sigma_nodes,Nphi,int_s);

Ureg_param = disk_project_regular(U,D1s,D2s,sigma_nodes,k_all);
    dFdc = d1*dFdg + d2*Ureg_param(:,int_s);
dFdomega = Up(:,int_s);

dphi = phase_derivative(U,k_all);
phase_dir = dphi(:,int_s);
phase_dir = phase_dir(:);

phase_norm = sum(phase_dir.^2.*quad_weights);
w_phase = phase_dir.*quad_weights/max(phase_norm,eps);

% Set dc/ds = 1 and solve for U_c,omega_c.
rhs = -[dFdc(:);0];

[Lb,Ub,Pb] = build_blocks_gamma( ...
    U,mu2,gamma,R_in,c_param,D1s,D2s,sigma_nodes,...
    int_s,Nint_r,Nphi,k_all);

P_inv = @(v) apply_block_prec(v,Lb,Ub,Pb,Nphi,Nint_r);

Jv = @(w) tangent_matvec( ...
    w,U,mu2,omega,gamma,R_in,c_param,...
    D1s,D2s,sigma_nodes,Nphi,Nr,int_s,...
    dFdomega(:),w_phase,scale);

% The tangent system is also bordered by the phase equation.  Use the same
% Schur-complement idea so the rotational near-null direction is removed by
% the preconditioner rather than left for GMRES.
Bborder = dFdomega(:);
Cborder = scale*w_phase.';
BP = P_inv(Bborder);
Sborder = regularize_small_schur(-Cborder*BP);
Paug = @(v) bordered_schur_prec(v,P_inv,BP,Cborder,Sborder,n_dof);

[y,flag,relres] = gmres( ...
    @(y) Jv(Paug(y)), ...
    rhs, ...
    60,gmres_tol,8);
dz = Paug(y);

if flag ~= 0
    warning('Initial tangent GMRES flag=%d, relres=%.3e.',flag,relres);
end

tang_U_raw = dz(1:n_dof);
tang_omega_raw = dz(n_dof+1);

tang_c_raw = 1;

t_norm = sqrt(sum(tang_U_raw.^2.*quad_weights) + tang_c_raw^2);

tang_U = tang_U_raw/t_norm;
tang_omega = tang_omega_raw/t_norm;
tang_c = tang_c_raw/t_norm;

end


% =========================================================================
%  Initial tangent matvec
% =========================================================================
function Jv = tangent_matvec( ...
    w,U,mu2,omega,gamma,R_in,c_param,...
    D1s,D2s,sigma_nodes,Nphi,Nr,int_s,...
    dFdomega,w_phase,scale)
% Purpose: Applies the phase-bordered tangent linearization.

Nint_r = length(int_s);
n_dof = Nphi*Nint_r;

dU_int = w(1:n_dof);
domega = real(w(n_dof+1));

dU_full = zeros(Nphi,Nr+1);
dU_full(:,int_s) = reshape(dU_int,Nphi,Nint_r);

JdU_full = jacobian_action( ...
    dU_full,U,mu2,omega,gamma,R_in,c_param,...
    D1s,D2s,sigma_nodes,Nphi);

Jpde = JdU_full(:,int_s);
Jpde = Jpde(:) + domega*dFdomega;

phase_row = scale*sum(dU_int.*w_phase);

Jv = [Jpde;phase_row];

end


% =========================================================================
%  TRUE PSEUDO-ARCLENGTH TANGENT AT AN ACCEPTED STATE
% =========================================================================
function [tang_U,tang_omega,tang_c,ok,lin_rel] = compute_true_tangent( ...
    U,c,omega,mu2,mu1_star,mu2_star,d1,d2,R_in,c_param,...
    Nr,Nphi,int_s,Nint_r,n_dof,D1s,D2s,sigma_nodes,k_all,...
    quad_weights,gmres_tol,scale,tang_U_old,tang_c_old)
% Purpose: Recomputes a true pseudo-arclength tangent at an accepted state.
% "True" means obtained from the linearized equations rather than a secant.

% Solve the differentiated equilibrium/phase equations together with one
% orientation row against the PREVIOUS tangent:
%
%   F_U U_s + F_omega omega_s + F_c c_s = 0,
%   <U_s,U_phi> = 0,
%   <U_s,t_U_old>_w + c_s t_c_old = 1.
%
% The final normalization produces unit arclength.  This tangent is independent
% of the size of the preceding continuation step.

gamma = mu1_star - R_in + c*d1;
mu2 = mu2_star + c*d2;

[~,Up] = residual_fixed( ...
    U,mu2,omega,gamma,R_in,c_param,D1s,D2s,sigma_nodes,Nphi);

dFdg = get_dFdg( ...
    U,mu2,omega,gamma,R_in,c_param,...
    D1s,D2s,sigma_nodes,Nphi,int_s);
Ureg_param = disk_project_regular(U,D1s,D2s,sigma_nodes,k_all);
    dFdc = d1*dFdg + d2*Ureg_param(:,int_s);
dFdomega = Up(:,int_s);

dphi = phase_derivative(U,k_all);
phase_dir = dphi(:,int_s);
phase_dir = phase_dir(:);
phase_norm = sum(phase_dir.^2.*quad_weights);

ok = false;
lin_rel = inf;
tang_U = tang_U_old;
tang_omega = 0;
tang_c = tang_c_old;

if phase_norm < 1e-14
    return;
end
w_phase = phase_dir.*quad_weights/phase_norm;

Jv = @(w) continuation_matvec( ...
    w,U,mu2,omega,gamma,R_in,c_param,...
    D1s,D2s,sigma_nodes,Nphi,Nr,int_s,...
    dFdomega(:),dFdc(:),w_phase,...
    tang_U_old,tang_c_old,quad_weights,scale);

[Lb,Ub,Pb] = build_blocks_gamma( ...
    U,mu2,gamma,R_in,c_param,D1s,D2s,sigma_nodes,...
    int_s,Nint_r,Nphi,k_all);
P0 = @(v) apply_block_prec(v,Lb,Ub,Pb,Nphi,Nint_r);

Bborder = [dFdomega(:),dFdc(:)];
Cborder = [scale*w_phase.'; (tang_U_old.*quad_weights).'];
Dborder = [0,0;0,tang_c_old];
BP = zeros(n_dof,2);
BP(:,1) = P0(Bborder(:,1));
BP(:,2) = P0(Bborder(:,2));
Sborder = regularize_small_schur(Dborder-Cborder*BP);
Paug = @(v) bordered_schur_prec(v,P0,BP,Cborder,Sborder,n_dof);

rhs = [zeros(n_dof+1,1);1];
[y,~,~] = gmres(@(y) Jv(Paug(y)),rhs,60,gmres_tol,8);
dz = Paug(y);
lin_rel = norm(Jv(dz)-rhs,inf)/max(norm(rhs,inf),eps);

% If the block approximation is inadequate, try the same inexpensive angular
% coupling correction used by the Newton corrector.
if ~isfinite(lin_rel) || lin_rel > 5e-2
    U2 = U(:,int_s).^2;
    coupling_field = -3*(U2-mean(U2,1));
    Pc = @(v) apply_coupling_corrected_prec(v,P0,coupling_field,Nphi,Nint_r);
    BPc = zeros(n_dof,2);
    BPc(:,1) = Pc(Bborder(:,1));
    BPc(:,2) = Pc(Bborder(:,2));
    Sc = regularize_small_schur(Dborder-Cborder*BPc);
    Paugc = @(v) bordered_schur_prec(v,Pc,BPc,Cborder,Sc,n_dof);
    [yc,~,~] = gmres(@(y) Jv(Paugc(y)),rhs,60,gmres_tol,8);
    dzc = Paugc(yc);
    relc = norm(Jv(dzc)-rhs,inf)/max(norm(rhs,inf),eps);
    if isfinite(relc) && relc < lin_rel
        dz = dzc;
        lin_rel = relc;
    end
end

if ~all(isfinite(dz)) || ~isfinite(lin_rel) || lin_rel > 5e-2
    return;
end

u_raw = dz(1:n_dof);
omega_raw = real(dz(n_dof+1));
c_raw = real(dz(n_dof+2));
nrm = sqrt(sum(u_raw.^2.*quad_weights)+c_raw^2);
if ~isfinite(nrm) || nrm <= 0
    return;
end

tang_U = u_raw/nrm;
tang_omega = omega_raw/nrm;
tang_c = c_raw/nrm;

% Preserve orientation continuously.
orient = sum(tang_U.*tang_U_old.*quad_weights)+tang_c*tang_c_old;
if orient < 0
    tang_U = -tang_U;
    tang_omega = -tang_omega;
    tang_c = -tang_c;
end
ok = true;
end


% =========================================================================
%  CONTINUATION CORRECTOR
% =========================================================================
function [U_new,gamma_new,mu2_new,omega_new,c_new,conv,lin_rel_max, ...
    phys_inf,leak_inf,ang_tail,mode_leak] = continuation_corrector( ...
    U_pred,c_pred,omega_old,mu1_star,mu2_star,d1,d2,...
    R_in,c_param,Nr,Nphi,int_s,Nint_r,n_dof,...
    D1s,D2s,sigma_nodes,k_all,quad_weights,...
    U_anchor,c_anchor,tang_U,tang_c,arc_step,...
    gmres_tol,max_newton,newton_tol,max_newton_tol,scale)
% Newton-corrects one pseudo-arclength predictor.

U = U_pred;
c = c_pred;
omega = omega_old;

conv = false;
lin_rel_max = 0;
phys_inf = NaN;
leak_inf = NaN;
ang_tail = NaN;
mode_leak = NaN(floor(Nphi/2)+1,1);

% Reuse the expensive Fourier-block LU preconditioner for a few Newton
% iterations.  This changes only the preconditioner, never the Newton
% equations.  A degraded Krylov solve below forces an immediate fresh rebuild.
Lb_cache = []; Ub_cache = []; Pb_cache = [];
prec_age = inf;
prec_refresh = 2;

dphi_anchor = phase_derivative(U_anchor,k_all);
phase_dir = dphi_anchor(:,int_s);
phase_dir = phase_dir(:);

phase_norm = sum(phase_dir.^2.*quad_weights);

if phase_norm < 1e-14
    error(['Phase direction became numerically zero during continuation. ', ...
           'The accepted state has collapsed to an axisymmetric branch; ', ...
           'this should no longer occur when the non-axisymmetric amplitude pin succeeds.']);
end

w_phase = phase_dir.*quad_weights/phase_norm;

for iter = 1:max_newton

    gamma = mu1_star - R_in + c*d1;
    mu2 = mu2_star + c*d2;

    if gamma <= 0
        break;
    end

    [F_full,Up,Fphys,Fproj,Ureg_diag] = residual_fixed( ...
        U,mu2,omega,gamma,R_in,c_param,...
        D1s,D2s,sigma_nodes,Nphi);

    F_int = F_full(:,int_s);
    F_vec = F_int(:);

    diff_U = U(:,int_s)-U_anchor(:,int_s);

    phase_val = sum(diff_U(:).*w_phase);

    sec_val = sum(diff_U(:).*tang_U.*quad_weights) ...
              + (c-c_anchor)*tang_c - arc_step;

    errF = norm(F_vec,inf);

    fprintf('  iter %2d: ||F||=%.3e |phase|=%.3e |sec|=%.3e c=%.8f\n',...
            iter,errF,abs(phase_val),abs(sec_val),c);

    if errF <= newton_tol && abs(phase_val) <= newton_tol ...
            && abs(sec_val) <= newton_tol

        phys_inf = norm(reshape(Fphys(:,int_s),[],1),inf);
        Fleak = Fphys - Fproj;
        leak_inf = norm(reshape(Fleak(:,int_s),[],1),inf);

        % Resolve the radial leak by |m|.  This costs one FFT only at a
        % converged Newton iterate and drives the adaptive p-refinement.
        Fleak_hat = fft(Fleak(:,int_s),[],1)/Nphi;
        mode_leak = zeros(floor(Nphi/2)+1,1);
        for jj = 1:Nphi
            m_here = abs(k_all(jj));
            mode_leak(m_here+1) = max(mode_leak(m_here+1), ...
                                      max(abs(Fleak_hat(jj,:))));
        end

        Uf_diag = fft(Ureg_diag(:,int_s),[],1)/Nphi;
        amp_m = max(abs(Uf_diag),[],2);
        amp_max = max(amp_m);
        tail_mask = abs(k_all(:)) >= floor(Nphi/3);
        if amp_max == 0 || ~any(tail_mask)
            ang_tail = 0;
        else
            ang_tail = max(amp_m(tail_mask))/amp_max;
        end

        conv = true;
        break;
    end

    % INEXACT-NEWTON CAP ACCEPTANCE.  If the full augmented residual is
    % already below the declared hard accuracy cap, the predictor /
    % current Newton iterate is already accurate enough.
    dFdg = get_dFdg( ...
        U,mu2,omega,gamma,R_in,c_param,...
        D1s,D2s,sigma_nodes,Nphi,int_s);

    Ureg_param = disk_project_regular(U,D1s,D2s,sigma_nodes,k_all);
    dFdc = d1*dFdg + d2*Ureg_param(:,int_s);
    dFdomega = Up(:,int_s);

    rebuild_prec = isempty(Lb_cache) || prec_age >= prec_refresh;
    if rebuild_prec
        [Lb_cache,Ub_cache,Pb_cache] = build_blocks_gamma( ...
            U,mu2,gamma,R_in,c_param,D1s,D2s,sigma_nodes,...
            int_s,Nint_r,Nphi,k_all);
        prec_age = 0;
    else
        prec_age = prec_age + 1;
    end
    P_inv = @(v) apply_block_prec(v,Lb_cache,Ub_cache,Pb_cache,Nphi,Nint_r);

    rhs_aug = -[F_vec;scale*phase_val;sec_val];

    Jv = @(w) continuation_matvec( ...
        w,U,mu2,omega,gamma,R_in,c_param,...
        D1s,D2s,sigma_nodes,Nphi,Nr,int_s,...
        dFdomega(:),dFdc(:),w_phase,...
        tang_U,tang_c,quad_weights,scale);

    % Full bordered Schur-complement preconditioner.  The second scalar row is
    % the pseudo-arclength equation, whose derivative with respect to c is
    % tang_c.  Including it in the Schur block is crucial close to folds.
    Bborder = [dFdomega(:), dFdc(:)];
    Cborder = [scale*w_phase.'; (tang_U.*quad_weights).'];
    Dborder = [0,0;0,tang_c];
    BP = zeros(n_dof,2);
    BP(:,1) = P_inv(Bborder(:,1));
    BP(:,2) = P_inv(Bborder(:,2));
    Sborder = Dborder - Cborder*BP;
    Sborder = regularize_small_schur(Sborder);
    Paug = @(v) bordered_schur_prec(v,P_inv,BP,Cborder,Sborder,n_dof);

    [y,flag,relres] = gmres( ...
        @(y) Jv(Paug(y)), ...
        rhs_aug, ...
        60,gmres_tol,8);
    dw = Paug(y);
    lin_abs = norm(Jv(dw)-rhs_aug,inf);
    rhs_norm = norm(rhs_aug,inf);
    lin_rel = lin_abs/max(rhs_norm,eps);
    % Mixed absolute/relative inexact-Newton requirement.  Far from
    % convergence this is the familiar 5%% relative criterion.  Once the
    % Newton right-hand side is tiny, however, never demand an absolute
    % linear defect much smaller than the nonlinear accuracy scale.
    lin_abs_floor = 0.25*max_newton_tol;
    lin_allowed = max(5e-2*rhs_norm,lin_abs_floor);
    lin_ok = isfinite(lin_abs) && lin_abs <= lin_allowed;

    % If a reused preconditioner has become stale, rebuild it once and retry
    % the same Newton equation before declaring the corrector unusable.
    if ~rebuild_prec && ~lin_ok
        [Lb_cache,Ub_cache,Pb_cache] = build_blocks_gamma( ...
            U,mu2,gamma,R_in,c_param,D1s,D2s,sigma_nodes,...
            int_s,Nint_r,Nphi,k_all);
        prec_age = 0;
        P_inv = @(v) apply_block_prec(v,Lb_cache,Ub_cache,Pb_cache,Nphi,Nint_r);
        BP(:,1) = P_inv(Bborder(:,1));
        BP(:,2) = P_inv(Bborder(:,2));
        Sborder = regularize_small_schur(Dborder - Cborder*BP);
        Paug = @(v) bordered_schur_prec(v,P_inv,BP,Cborder,Sborder,n_dof);
        [y,flag,relres] = gmres(@(y) Jv(Paug(y)),rhs_aug,60,gmres_tol,8);
        dw = Paug(y);
        lin_abs = norm(Jv(dw)-rhs_aug,inf);
        rhs_norm = norm(rhs_aug,inf);
        lin_rel = lin_abs/max(rhs_norm,eps);
        lin_allowed = max(5e-2*rhs_norm,lin_abs_floor);
        lin_ok = isfinite(lin_abs) && lin_abs <= lin_allowed;
    end

    % If a freshly rebuilt block preconditioner is still unusable, the likely
    % culprit is the angular coupling in -3U^2 that the block approximation
    % omits.  Invoke one first-order Neumann correction only in this difficult
    % region.  Easy continuation steps therefore retain the original cheap
    % preconditioner and pay no extra cost.
    if ~lin_ok
        P0_inv = @(v) apply_block_prec(v,Lb_cache,Ub_cache,Pb_cache,Nphi,Nint_r);
        U2 = U(:,int_s).^2;
        coupling_field = -3*(U2 - mean(U2,1));
        Pc_inv = @(v) apply_coupling_corrected_prec( ...
            v,P0_inv,coupling_field,Nphi,Nint_r);
        BPc = zeros(n_dof,2);
        BPc(:,1) = Pc_inv(Bborder(:,1));
        BPc(:,2) = Pc_inv(Bborder(:,2));
        Sc = regularize_small_schur(Dborder - Cborder*BPc);
        Paugc = @(v) bordered_schur_prec(v,Pc_inv,BPc,Cborder,Sc,n_dof);
        [yc,flagc,relresc] = gmres(@(y) Jv(Paugc(y)),rhs_aug,60,gmres_tol,8);
        dwc = Paugc(yc);
        lin_absc = norm(Jv(dwc)-rhs_aug,inf);
        lin_relc = lin_absc/max(rhs_norm,eps);
        if isfinite(lin_absc) && lin_absc < lin_abs
            y = yc; flag = flagc; relres = relresc; dw = dwc;
            lin_abs = lin_absc; lin_rel = lin_relc;
            lin_ok = lin_abs <= lin_allowed;
            fprintf('    Angular-coupling rescue improved absolute linear defect to %.2e.\n',lin_abs);
        end
    end

    lin_rel_max = max(lin_rel_max,lin_rel);
    fprintf(['    GMRES: flag=%d relres=%.2e actual-linear-relres=%.2e ',...
             'abs-defect=%.2e allowed=%.2e\n'],...
            flag,relres,lin_rel,lin_abs,lin_allowed);

    if ~all(isfinite(dw)) || ~isfinite(lin_abs) || ~lin_ok
        fprintf('    Continuation Newton linear solve is not usable at the required nonlinear accuracy.\n');
        break;
    end

    % Apply the accepted bordered Newton correction directly.
    % The outer continuation loop already controls the predictor size by
    % reducing arclength after a failed corrector; do not add a second
    % residual-decrease line search near the nonlinear tolerance floor.
    U(:,int_s) = U(:,int_s) + reshape(dw(1:n_dof),Nphi,Nint_r);
    U(:,1) = 0;
    U = disk_restore_center(U,D1s,k_all);
    omega = omega + real(dw(n_dof+1));
    c = c + real(dw(n_dof+2));
end

c_new = c;
gamma_new = mu1_star - R_in + c_new*d1;
mu2_new = mu2_star + c_new*d2;
omega_new = omega;
U_new = U;

end


% =========================================================================
%  CONTINUATION BORDERED MATVEC
% =========================================================================
function Jv = continuation_matvec( ...
    w,U,mu2,omega,gamma,R_in,c_param,...
    D1s,D2s,sigma_nodes,Nphi,Nr,int_s,...
    dFdomega,dFdc,w_phase,tang_U,tang_c,...
    quad_weights,scale)
% Applies the fully bordered continuation Jacobian.

Nint_r = length(int_s);
n_dof = Nphi*Nint_r;

dU_int = w(1:n_dof);
domega = real(w(n_dof+1));
dc = real(w(n_dof+2));

dU_full = zeros(Nphi,Nr+1);
dU_full(:,int_s) = reshape(dU_int,Nphi,Nint_r);

JdU_full = jacobian_action( ...
    dU_full,U,mu2,omega,gamma,R_in,c_param,...
    D1s,D2s,sigma_nodes,Nphi);

Jpde = JdU_full(:,int_s);
Jpde = Jpde(:) + domega*dFdomega + dc*dFdc;

phase_row = scale*sum(dU_int.*w_phase);

sec_row = sum(dU_int.*tang_U.*quad_weights) ...
          + dc*tang_c;

Jv = [Jpde;phase_row;sec_row];

end


% =========================================================================
%  FOURIER-BLOCK PRECONDITIONER
% =========================================================================
function [Lb,Ub,Pb] = build_blocks_gamma( ...
    U,mu2,gamma,R_in,c_param,D1s,D2s,sigma_nodes,...
    int_s,Nint_r,Nphi,k_all)
% Builds Fourier-block LU factors for the PDE preconditioner.

Nr = length(sigma_nodes)-1;

Lb = cell(Nphi,1);
Ub = cell(Nphi,1);
Pb = cell(Nphi,1);

I_int = eye(Nint_r);
int_pos = 2:Nr;

% Use the same resolved state as the true residual/Jacobian.
Ureg = disk_project_regular(U,D1s,D2s,sigma_nodes,k_all);
Umean2 = mean(Ureg(:,int_s).^2,1)';

% Q imposes the intermediate b.c. (Delta u)(R_out)=0.
Q = eye(Nr);
Q(1,1) = 0;

% No second persistent modal cache here: disk_modal_laplacian_unscaled() 
% and disk_modal_projector_int() are already rank-aware, and a second cache 
% keyed only by Nr/Nphi becomes stale immediately after adaptive K_m 
% refinement and gives GMRES a preconditioner for the old radial space.
max_m = max(abs(k_all));
factored_for_m = cell(max_m+1,1);

for mi = 1:Nphi

    m = abs(k_all(mi));

    if ~isempty(factored_for_m{m+1})
        src = factored_for_m{m+1};
        Lb{mi} = Lb{src};
        Ub{mi} = Ub{src};
        Pb{mi} = Pb{src};
        continue;
    end

    % These helper calls are cheap after the first build because their own
    % caches are keyed by the current adaptive rank K_m.
    Lraw = disk_modal_laplacian_unscaled(m,D1s,D2s,sigma_nodes)/gamma^2;
    Pint = disk_modal_projector_int(m,D1s,D2s,sigma_nodes);

    E = zeros(Nr,Nint_r);
    E(int_pos,:) = eye(Nint_r);

    % Physical SH block before resolved-space projection.
    L1 = Q*Lraw*E;
    Aphys = (-Lraw*L1 - 2*L1 - E);
    Aphys = Aphys(int_pos,:) ...
            + (c_param+mu2)*I_int ...
            - 3*diag(Umean2);

    % Exact same extension used by jacobian_action:
    %
    %     Aext = P Aphys P + (I-P).
    %
    % The complement therefore has eigenvalue exactly 1, independent of
    % mu2.  Only genuine resolved PDE directions can become singular.
    Am = Pint*Aphys*Pint + (I_int-Pint);

    rc = rcond(Am);
    if ~isfinite(rc) || rc < 1e-13
        eta = 1e-12*max(1,norm(Am,inf));
        Am = Am + eta*I_int;
    end

    [Lb{mi},Ub{mi},Pb{mi}] = lu(Am);
    factored_for_m{m+1} = mi;
end

end


% =========================================================================
%  APPLY FOURIER-BLOCK PRECONDITIONER
% =========================================================================
function v_out = apply_block_prec(v_in,Lb,Ub,Pb,Nphi,Nint_r)
% Applies the Fourier-block PDE preconditioner.

n_dof = Nphi*Nint_r;

v_pde = v_in(1:n_dof);
v_extra = v_in(n_dof+1:end);

V = reshape(v_pde,Nphi,Nint_r);

Vf = fft(V,[],1);
Xf = zeros(Nphi,Nint_r);

for mi = 1:Nphi
    Xf(mi,:) = ...
        (Ub{mi}\(Lb{mi}\(Pb{mi}*Vf(mi,:).'))).';
end

X = real(ifft(Xf,[],1));

v_out = [X(:);v_extra];

end


% =========================================================================
%  COUPLING-CORRECTED FOURIER-BLOCK PRECONDITIONER
% =========================================================================
function v_out = apply_coupling_corrected_prec(v_in,P0_inv,coupling_field,Nphi,Nint_r)
% Adds a first-order correction for angular nonlinear coupling.
% P0_inv is the existing Fourier-block inverse, which contains the exact
% fourth-order radial operator and the angular mean of -3U^2.  The true
% Jacobian differs by the pointwise angular coupling
%
%       C v = -3 ( U^2 - <U^2>_phi ) v.
%
% One Neumann/Richardson correction gives
%
%       (A0+C)^{-1} ~= P0 - P0*C*P0.
%
% This adds one extra cheap block solve and one pointwise multiplication.  It
% does not change the Jacobian or nonlinear equations; it only improves the
% right preconditioner used by GMRES.

n_dof = Nphi*Nint_r;

% First block solve z0 = P0*b.
z0 = P0_inv(v_in);
z0_pde = z0(1:n_dof);
Z0 = reshape(z0_pde,Nphi,Nint_r);

% Omitted non-axisymmetric part of multiplication by -3U^2.
% coupling_field is precomputed once per Newton rescue, not once per GMRES
% preconditioner application.
Cz = coupling_field.*Z0;

% First Neumann correction z = z0 - P0*C*z0.
cvec = [Cz(:); zeros(numel(v_in)-n_dof,1)];
pc = P0_inv(cvec);
v_out = z0 - pc;

end


% =========================================================================
%  BORDERED SCHUR-COMPLEMENT PRECONDITIONER
% =========================================================================
function z = bordered_schur_prec(v,P_inv,BP,C,S,n_dof)
% Applies the bordered Schur-complement preconditioner.
% Approximate inverse of
%       [A B; C D]
% using P_inv ~= A^{-1} and the precomputed Schur complement
%       S = D - C*P_inv*B.
% BP contains P_inv*B.  This routine is deliberately small/dense only in the
% number of border variables (one or two); all large solves remain Fourier-block.

f = v(1:n_dof);
g = v(n_dof+1:end);

x0 = P_inv(f);
y = S \ (g - C*x0);
x = x0 - BP*y;

z = [x;y];
end


% =========================================================================
%  SMALL SCHUR REGULARIZATION
% =========================================================================
function S = regularize_small_schur(S)
% Regularizes a tiny Schur complement only when needed.
% The bordered Schur matrix is only 1x1 or 2x2.  At a genuine branch point it
% can be small, but it should not be numerically singular once the phase and
% amplitude/arclength conditions are independent.  Add only a roundoff-scale
% diagonal shift if necessary; this changes the preconditioner, not the PDE.

if isempty(S)
    return;
end

if any(~isfinite(S(:)))
    error('Non-finite bordered Schur complement encountered.');
end

if size(S,1) == 1
    if abs(S(1)) < 1e-12
        S(1) = S(1) + sign_nonzero(S(1))*1e-10;
    end
else
    rc = rcond(S);
    if ~isfinite(rc) || rc < 1e-10
        eta = 1e-10*max(1,norm(S,inf));
        S = S + eta*eye(size(S));
    end
end
end


function s = sign_nonzero(x)
% Returns the sign of x, with zero mapped to +1.
if x < 0
    s = -1;
else
    s = 1;
end
end


% =========================================================================
%  PHASE DERIVATIVE
% =========================================================================
function dphi = phase_derivative(U,k_all)
% Computes the angular derivative used in the phase condition.

k1 = k_all; k1(numel(k1)/2+1) = 0;
dphi = real(ifft((1i*k1).*fft(U,[],1),[],1));

end


% =========================================================================
%  QUADRATURE WEIGHTS
% =========================================================================
function quad_weights = make_quad_weights( ...
    gamma,R_in,sigma_nodes,int_s,Nphi)
% Builds area quadrature weights on the interior disk grid.

Nint_r = length(int_s);
n_dof = Nphi*Nint_r;

[sigma_sorted,srt] = sort(sigma_nodes);

w_sorted = trapezoid_weights(sigma_sorted);

w_full = zeros(length(sigma_nodes),1);
w_full(srt) = w_sorted;

sigma_int = sigma_nodes(int_s);
r_int = R_in + gamma*sigma_int;

dphi = 2*pi/Nphi;

quad_weights = zeros(n_dof,1);

for j = 1:Nint_r
    wt = r_int(j)*gamma*w_full(int_s(j))*dphi;
    quad_weights((j-1)*Nphi+(1:Nphi)) = wt;
end

end


% =========================================================================
%  NONUNIFORM TRAPEZOID WEIGHTS
% =========================================================================
function w = trapezoid_weights(x)
% Returns trapezoidal weights on a nonuniform 1D grid.

n = length(x);

if n < 2
    w = ones(size(x));
    return;
end

w = zeros(size(x));

w(1) = (x(2)-x(1))/2;
w(end) = (x(end)-x(end-1))/2;

for j = 2:n-1
    w(j) = (x(j+1)-x(j-1))/2;
end

end


% =========================================================================
%  AUGMENTED RESIDUAL MEASURE (unused, kept for interface parity)
% =========================================================================
function val = augmented_measure(F,cond1,cond2)
% Measures the infinity norm of the bordered Newton residual.

val = max([norm(F,inf),abs(cond1),abs(cond2)]);

end


% =========================================================================
%  FOURIER WAVENUMBERS
% =========================================================================
function k = wavenums(N)
% Returns FFT-compatible integer angular wavenumbers.

if mod(N,2) ~= 0
    error('Nphi must be even.');
end

k = [0:N/2,-N/2+1:-1]';

end


% =========================================================================
%  CHEBYSHEV DIFFERENTIATION MATRIX
% =========================================================================
function [D,x] = cheb(N)
% Builds the Chebyshev differentiation matrix and nodes.

if N == 0
    D = 0;
    x = 1;
    return;
end

x = cos(pi*(0:N)/N)';

c = [2;ones(N-1,1);2].*(-1).^(0:N)';

X = repmat(x,1,N+1);
dX = X-X';

D = (c*(1./c)')./(dX+eye(N+1));
D = D-diag(sum(D,2));

end


% =========================================================================
%  DISK CENTER RECONSTRUCTION
% =========================================================================
function U = disk_restore_center(U,D1s,k_all)
% Reconstructs the center value required by disk regularity.
% Recover the disk-center values from the positive-radius unknowns.
% The m=0 mode satisfies u_r(0)=0; all m~=0 modes vanish at r=0.

Nr = size(U,2)-1;
Upos = U(:,1:Nr);
Uf = fft(Upos,[],1);

center = zeros(1,size(U,1));
coeff0 = -D1s(end,1:Nr)/D1s(end,end);
center0 = coeff0*Uf(1,:).';
center(1) = real(center0);

% The center has only the axisymmetric Fourier component for a smooth disk
% function. Nonzero angular modes vanish there.  This routine is also used
% for Delta u, since Delta maps smooth disk functions to smooth disk
% functions; in particular, Delta u(0) is generally NONZERO.
U(:,end) = real(ifft(center(:),[],1));

end


% =========================================================================
%  DISK MODAL RADIAL LAPLACIAN (regularity-projected disk operator)
% =========================================================================
function Lm = disk_modal_laplacian_unscaled(m,D1s,D2s,sigma_nodes)
% Builds the regular radial Laplacian for Fourier mode m.
%
% Every angular mode uses the natural disk Dirichlet basis J_m(j_{m,k} sigma),
% so the radial spaces are regular at sigma=0, vanish at sigma=1, are nested
% when K_m increases, and diagonalize the radial Laplacian.  Using one basis
% family for all m also avoids the severe conditioning loss of the previous
% high-m polynomial fallback.
%
% The cache is rank-aware: if adaptive refinement changes K_m, only that
% mode is rebuilt.

%#ok<INUSD>
persistent cache_sigma cache_map cache_rank

sigma_nodes = sigma_nodes(:);
Nr = length(sigma_nodes)-1;
sigma_pos = sigma_nodes(1:Nr);

if isempty(cache_sigma) || numel(cache_sigma) ~= numel(sigma_nodes) || ...
        max(abs(cache_sigma-sigma_nodes)) > 1e-14
    cache_sigma = sigma_nodes;
    cache_map = containers.Map('KeyType','double','ValueType','any');
    cache_rank = containers.Map('KeyType','double','ValueType','double');
end

Kreg = disk_regular_basis_size(m,Nr);

if isKey(cache_map,m) && isKey(cache_rank,m) && cache_rank(m) == Kreg
    Lm = cache_map(m);
    return;
end

z = besselj_zeros_scan(m,Kreg);
B = besselj(m,sigma_pos*z.');
B(1,:) = 0;                    % exact outer Dirichlet boundary
LB = B .* (-z.'.^2);           % Delta_m B_k = -j_{m,k}^2 B_k

sv_tol = 1e-13*max(1,norm(B,2));
Pcoef = pinv(B,sv_tol);
Lm = LB*Pcoef;

cache_map(m) = Lm;
cache_rank(m) = Kreg;

end


% =========================================================================
%  REGULAR RADIAL BASIS SIZE
% =========================================================================
function Kreg = disk_regular_basis_size(m,Nr)
% Returns the active regular radial rank for mode m.
Kreg = disk_radial_rank('get',abs(m),Nr,0);
end


function out = disk_radial_rank(action,m,Nr,value)
% Stores, resets, or updates adaptive radial ranks by mode.
%
% Baseline ranks are deliberately modest and general; no assumption is made
% on l1, l2, or gcd(l1,l2).  During continuation, only modes whose measured
% radial residual becomes significant are enriched.
%
% action = 'get'   : return current K_m
% action = 'set'   : set K_m
% action = 'reset' : discard all adaptive enrichments

persistent K_override Nr_saved

if isempty(Nr_saved) || Nr_saved ~= Nr
    Nr_saved = Nr;
    K_override = containers.Map('KeyType','double','ValueType','double');
end

m = abs(round(m));

if strcmp(action,'reset')
    K_override = containers.Map('KeyType','double','ValueType','double');
    out = [];
    return;
end

% Same inexpensive baseline used in the previously resolved solver.
if m <= 3
    Kbase = 48;
elseif m <= 6
    Kbase = 40;
elseif m <= 12
    Kbase = 30;
elseif m <= 24
    Kbase = 18;
else
    Kbase = 12;
end
Kbase = min(Kbase,Nr-1);

switch action
    case 'get'
        if isKey(K_override,m)
            out = K_override(m);
        else
            out = Kbase;
        end

    case 'set'
        knew = max(Kbase,min(round(value),Nr-1));
        K_override(m) = knew;
        out = knew;

    otherwise
        error('Unknown disk_radial_rank action "%s".',action);
end

end


function [did_refine,modes,oldK,newK,leaks] = adapt_disk_radial_ranks( ...
    mode_leak,total_leak,Nr,sigma_nodes,abs_floor,relative_fraction, ...
    mode_threshold_cap,rank_increment,max_modes,rank_max,cond_max)
% Enrich the worst under-resolved |m|-blocks/radial mode spaces.
%
% This routine is called only after a converged Newton corrector. Candidate
% ranks are checked against the actual Fourier-Bessel collocation matrix, so
% high angular modes are never pushed into an ill-conditioned radial space.

did_refine = false;
modes = [];
oldK = [];
newK = [];
leaks = [];

if isempty(mode_leak) || ~all(isfinite(mode_leak)) || ~isfinite(total_leak)
    return;
end

% Early in the run, scale the trigger with the total leak.  Later, cap the
% threshold so that several moderately under-resolved modes cannot hide below
% an ever-growing relative threshold while the total leak drifts upward.
threshold = max(abs_floor, ...
                min(relative_fraction*total_leak,mode_threshold_cap));
[sorted_leaks,order] = sort(mode_leak,'descend');

for jj = 1:numel(order)
    if sorted_leaks(jj) < threshold
        break;
    end

    m = order(jj)-1;
    Kold = disk_regular_basis_size(m,Nr);

    if Kold >= rank_max
        continue;
    end

    Ktarget = min(Kold+rank_increment,rank_max);
    Knew = disk_safe_bessel_rank(m,Kold,Ktarget,sigma_nodes,cond_max);

    if Knew <= Kold
        continue;
    end

    disk_radial_rank('set',m,Nr,Knew);

    modes(end+1) = m; %#ok<AGROW>
    oldK(end+1) = Kold; %#ok<AGROW>
    newK(end+1) = Knew; %#ok<AGROW>
    leaks(end+1) = sorted_leaks(jj); %#ok<AGROW>
    did_refine = true;

    if numel(modes) >= max_modes
        break;
    end
end

end


function Ksafe = disk_safe_bessel_rank(m,Kold,Ktarget,sigma_nodes,cond_max)
% Chooses the largest well-conditioned requested Bessel rank.
%
% This check runs only when an adaptive refinement is requested, so its SVD
% cost is negligible compared with a continuation corrector.

Nr = length(sigma_nodes)-1;
sigma_int = sigma_nodes(2:Nr);
Ksafe = Kold;

for K = Ktarget:-1:(Kold+1)
    z = besselj_zeros_scan(m,K);
    B = besselj(m,sigma_int*z.');

    s = svd(B,'econ');
    if isempty(s) || s(end) <= 0
        continue;
    end

    kappa = s(1)/s(end);
    if isfinite(kappa) && kappa <= cond_max
        Ksafe = K;
        return;
    end
end

end


% =========================================================================
%  MODEWISE PROJECTOR ON INTERIOR RADIAL NODES
% =========================================================================
function Pint = disk_modal_projector_int(m,D1s,D2s,sigma_nodes)
% Builds the interior orthogonal projector onto the regular outer-Dirichlet radial subspace.
[Bint,Bpinv] = disk_modal_projection_data(m,D1s,D2s,sigma_nodes);
Pint = Bint*Bpinv;
Pint = 0.5*(Pint+Pint.');
end


% =========================================================================
%  LOW-RANK PROJECTION DATA FOR ONE FOURIER MODE
% =========================================================================
function [Bint,Bpinv] = disk_modal_projection_data(m,D1s,D2s,sigma_nodes)
% Returns the regular Bessel basis and pseudoinverse.
%
% Cache entries are keyed by both |m| and the current adaptive rank K_m.

%#ok<INUSD>
persistent cache_sigma B_cache Pinv_cache Rank_cache

sigma_nodes = sigma_nodes(:);
Nr = length(sigma_nodes)-1;
sigma_int = sigma_nodes(2:Nr);

if isempty(cache_sigma) || numel(cache_sigma) ~= numel(sigma_nodes) || ...
        max(abs(cache_sigma-sigma_nodes)) > 1e-14
    cache_sigma = sigma_nodes;
    B_cache = containers.Map('KeyType','double','ValueType','any');
    Pinv_cache = containers.Map('KeyType','double','ValueType','any');
    Rank_cache = containers.Map('KeyType','double','ValueType','double');
end

Kreg = disk_regular_basis_size(m,Nr);

if isKey(B_cache,m) && isKey(Rank_cache,m) && Rank_cache(m) == Kreg
    Bint = B_cache(m);
    Bpinv = Pinv_cache(m);
    return;
end

z = besselj_zeros_scan(m,Kreg);
Bint = besselj(m,sigma_int*z.');

sv_tol = 1e-13*max(1,norm(Bint,2));
Bpinv = pinv(Bint,sv_tol);

B_cache(m) = Bint;
Pinv_cache(m) = Bpinv;
Rank_cache(m) = Kreg;

end


% =========================================================================
%  PROJECT A FULL DISK FIELD ONTO THE RESOLVED REGULAR RADIAL SUBSPACE
% =========================================================================
function Uproj = disk_project_regular(U,D1s,D2s,sigma_nodes,k_all)
% Projects all Fourier modes onto regular radial subspaces.

Nr = length(sigma_nodes)-1;
int_s = 2:Nr;
Nphi = size(U,1);

Uf = fft(U(:,int_s),[],1);
Pf = zeros(size(Uf));

% Apply P_m = B_m B_m^+ in factored low-rank form.  This avoids the dense
% 99x99 projector multiply inside every residual/Jacobian-vector product.
for mi=1:Nphi
    m = abs(k_all(mi));
    [Bint,Bpinv] = disk_modal_projection_data(m,D1s,D2s,sigma_nodes);
    coeff = Bpinv*Uf(mi,:).';
    Pf(mi,:) = (Bint*coeff).';
end

Uproj = zeros(size(U));
Uproj(:,int_s) = real(ifft(Pf,[],1));
Uproj(:,1)=0;
Uproj = disk_restore_center(Uproj,D1s,k_all);

end


% =========================================================================
%  DISK OPERATOR MANUFACTURED-SOLUTION TESTS
% =========================================================================
function disk_operator_tests(gamma,R_in,D1s,D2s,sigma_nodes,Nphi,Nr,k_all)
% Checks Laplacian and biharmonic actions on exact Bessel modes.
%
% These tests are independent of the nonlinear solver. They verify the
% central numerical issue in the disk formulation:
%
%   Delta (J_m(alpha r)e^{im phi}) = -alpha^2 J_m(alpha r)e^{im phi}.
%
% The center is excluded from the modal collocation array and is restored
% only when the full disk function is assembled.  A second test uses a
% Dirichlet Bessel eigenfunction at the outer boundary and checks the
% corresponding biharmonic identity Delta^2 u = alpha^4 u after the
% Delta u = 0 boundary condition is imposed.

fprintf('\n=== Disk manufactured-solution operator tests ===\n');
test_modes = unique([0,1,2,3,min(6,Nphi/2-1)]);

sigma_pos = sigma_nodes(1:Nr);
r = R_in + gamma*sigma_pos;

% The modal operator is built on an outer-Dirichlet radial space, so test it
% on exact Dirichlet Bessel eigenfunctions.
if abs(R_in) < 1e-14
    for m = test_modes(:).'
        alpha_m = besselj_zero(m,1)/gamma;
        Lm = disk_modal_laplacian_unscaled(m,D1s,D2s,sigma_nodes)/gamma^2;
        u = besselj(m,alpha_m*r);
        Lu_num = Lm*u;
        Lu_ex = -alpha_m^2*u;
        rel = norm(Lu_num-Lu_ex,inf)/max(1,norm(Lu_ex,inf));
        fprintf('  radial test m=%2d: relative Laplacian error = %.3e\n',m,rel);
    end

% Full disk test at exact Dirichlet eigenvalues.
    phi = (2*pi/Nphi)*(0:Nphi-1)';
    for m = test_modes(:).'
        alpha_m = besselj_zero(m,1)/gamma;
        U = zeros(Nphi,Nr+1);
        U(:,1:Nr) = cos(m*phi) * besselj(m,alpha_m*r).';
        U = disk_restore_center(U,D1s,k_all);

        [Lu,~] = laplacian_action(U,gamma,R_in,D1s,D2s,sigma_nodes,Nphi);
        Lu(:,1) = 0;
        LLu = laplacian_action(Lu,gamma,R_in,D1s,D2s,sigma_nodes,Nphi);

        U_int = U(:,2:Nr);
        Lu_int = Lu(:,2:Nr);
        LLu_int = LLu(:,2:Nr);

        rel1 = norm(Lu_int(:)+alpha_m^2*U_int(:),inf) / ...
               max(1,norm(alpha_m^2*U_int(:),inf));
        rel2 = norm(LLu_int(:)-alpha_m^4*U_int(:),inf) / ...
               max(1,norm(alpha_m^4*U_int(:),inf));

        fprintf(['  full test  m=%2d: Laplacian error = %.3e, ', ...
                 'biharmonic error = %.3e\n'],m,rel1,rel2);
    end
end
fprintf('===================================================\n\n');
end


% =========================================================================
%  BESSEL ZEROS / DERIVATIVE
% =========================================================================
function z = besselj_zero(m,k)
% Returns the kth positive zero of J_m.
zs = besselj_zeros_scan(m,k);
z = zs(k);
end


function zs = besselj_zeros_scan(m,K)
% Finds the first K positive zeros of J_m by safeguarded scanning.

persistent cache
if isempty(cache)
    cache = containers.Map('KeyType','char','ValueType','any');
end

key = sprintf('%d_%d',m,K);
if isKey(cache,key)
    zs = cache(key);
    return;
end

if m < 0 || floor(m) ~= m
    error('Bessel order m must be a nonnegative integer.');
end
if K < 1 || floor(K) ~= K
    error('Number of Bessel zeros K must be a positive integer.');
end

zs = zeros(K,1);
count = 0;

% For m>0, j_{m,1}>m.  Starting at x=m avoids severe small-x underflow for
% large orders while skipping no positive zero.  Keep a tiny positive start
% for m=0.
if m == 0
    x0 = 1e-8;
else
    x0 = double(m);
end

f0 = besselj(m,x0);
dx = pi/8;

for it = 1:20000
    x1 = x0 + dx;
    f1 = besselj(m,x1);

    if isfinite(f0) && isfinite(f1)
        if f1 == 0
            znew = x1;
        elseif f0*f1 < 0
            znew = fzero(@(xx)besselj(m,xx),[x0,x1]);
        else
            znew = NaN;
        end

        if isfinite(znew)
            count = count + 1;
            zs(count) = znew;
            if count == K
                cache(key) = zs;
                return;
            end
        end
    end

    x0 = x1;
    f0 = f1;
end

error('Could not locate the first %d zeros of J_%d.',K,m);
end


function jp = besselj_derivative(m,x)
% Evaluates the derivative of J_m using adjacent orders.

jp = 0.5*(besselj(m-1,x)-besselj(m+1,x));

end
