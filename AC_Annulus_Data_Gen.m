function annular_solver_fixed_domain()
%% Annular AC Solver: Fixed-domain formulation with secant continuation
%
% Rescale: gamma = mu1 - R_in, sigma = rho/gamma, sigma in [0,1]
% rho = r - R_in,  so r = gamma*sigma + R_in
%
% The PDE F(U; gamma, mu2) = 0 on the fixed domain sigma in [0,1]:
%
%   F = U_ss + (1/(sigma + R_in/gamma)) * U_s
%       + gamma^2/(gamma*sigma + R_in)^2 * U_phiphi
%       + mu2*gamma^2*U  -  gamma^2*U^3  = 0
%
% with Dirichlet b.c. at sigma=0 (inner, r=R_in) and sigma=1 (outer, r=mu1).
%
% The domain is always [0,1] x [0,2*pi], so the Chebyshev grid is fixed.
% gamma becomes an explicit unknown alongside omega.
%
% BORDERED SYSTEM (3 unknowns: U, omega, gamma):
%
%   [ dF/dU    dF/domega    dF/dgamma ] [dU     ]   [-F       ]
%   [ psi_U    0            0         ] [domega ] = [-psi     ]
%   [ sec_U    0            sec_gamma ] [dgamma ]   [-sec     ]
%
% where:
%   dF/dU * dU  : analytical Jacobian action (exact)
%   dF/domega   : d/domega (F) = omega * U_phi (exact)
%   dF/dgamma   : finite difference (G(gamma+eps) - G(gamma))/eps
%   psi         : L^2 phase condition <U - U_old, d_phi(U_old)>
%   sec         : secant/arc-length equation for gamma
%
% Preconditioner:
%   prec_type = 'block'   : Fourier-block LU (rebuilt each Newton iter)
%   prec_type = 'laplacian': A0 = Delta - delta, LU-factored once at start
%                            pc = @(y) U0 \ (L0 \ y)
clc; clear; close all;

% =========================================================================
% 1. Parameters
% =========================================================================
R_in = 4.0;  l1 = 3;  l2 = 0;  k1 = 1;  k2 = 2;
% Chebyshev grid size
N_ls = 200;
% Nr: radial grid size; Nphi: azimuthal grid size
Nr   = 100;   Nphi = 270;
% Co-rotating frame speed (starts at 0, solved as unknown)
omega = 0;
% Newton / GMRES settings
% gmres_tol: tolerance in GMRES
% max_newton: maximum number of iterations Newton's method goes through before halving the step
% newton_tol: tolerance for convergence in Newton's method
% flip_guess: if the amplitude squared are both negative, flip the signs of
% delta_1 and delta_2
flip_guess = 1;
% Preconditioner: 'block' (Fourier-block LU) or 'laplacian' (A0 = Delta - delta)
prec_type    = 'block';   % <-- change to 'laplacian' to use the new preconditioner
delta_prec   = 0.3;       % shift for the Laplacian preconditioner (delta > 0)
% Phase condition / scale
scale             = 1;
% If save_data = true, generated data will be saved
save_data = false;

% Secant continuation
% delta2_fixed: fixed mu2 throughout
% gamma_init: we start continuation at gamma = gamma_init + (mu1_start - R_in)
% gamma_step: continuation step size
% gamma_final: maximum gamma that the continutaion will stop at (if
% reached), which is gamma_final + (mu1_start - R_in)
% max_step: maximum number of continuation steps
% switch_after_accepted: accepted steps in initial direction before pure mu1
omega_thres = 1e10;
if l1 == 3 && l2 == 0 && k1 == 1 &&  k2 == 2
    R_in = 1.0;
    delta2_fixed  = 0;
    gamma_init   = 1e-1;
    gamma_step    = 5e-1;
    switch_after_accepted = 0;
    gamma_final     = 150;
    max_step = 500;
    gmres_tol    = 1e-9;
    max_newton   = 10;
    newton_tol   = 1.0e-9;
elseif l1 == 4 && l2 == 0 && k1 == 1 &&  k2 == 2
    delta2_fixed  = 1e-3;
    gamma_init   = 1e-3;
    gamma_step    = 5e-3;
    switch_after_accepted = 50;
    gamma_final     = 80;
    max_step = 10000;
    gmres_tol    = 1e-9;
    max_newton   = 10;
    newton_tol   = 1e-10;
elseif l1 == 5 && l2 == 0 && k1 == 1 &&  k2 == 2
    delta2_fixed  = 1e-2;
    gamma_init   = 5e-3;
    gamma_step    = 2e-2;
    switch_after_accepted = 20;
    gamma_final     = 80;
    max_step = 10000;
    gmres_tol    = 1e-9;
    max_newton   = 10;
    newton_tol   = 3e-10;
end
fprintf('Parameters: R_in=%.2f  l1=%d  l2=%d  k1=%d  k2=%d\n', R_in,l1,l2,k1,k2);

% =========================================================================
% 2. Find mu1_star and L-S Reduction (on original domain, for initial guess)
% =========================================================================
fprintf('Searching for mu1_star...\n');
R_range   = linspace(3,60,5000);
diff_vals = zeros(size(R_range));
for i = 1:length(R_range)
    Ro = R_range(i); [D_r,r_c] = cheb(60); Ds = 2/(Ro-R_in);
    rv = (Ro-R_in)/2*r_c + (Ro+R_in)/2;
    % Define operators L1 and L2 corresponding to l1 and l2
    L1 = (D_r*Ds)^2 + diag(1./rv)*(D_r*Ds) - diag(l1^2./rv.^2);
    L2 = (D_r*Ds)^2 + diag(1./rv)*(D_r*Ds) - diag(l2^2./rv.^2);
    % Sort the eigenvalues of L1 and L2
    e1 = sort(real(eig(-L1(2:end-1,2:end-1))));
    e2 = sort(real(eig(-L2(2:end-1,2:end-1))));
    diff_vals(i) = e1(k1) - e2(k2);
end
if all(diff_vals>0)||all(diff_vals<0), error('No crossing. Widen R_range.'); end
mu1_star = interp1(diff_vals, R_range, 0, 'pchip');
fprintf('  mu1_star = %.6f\n', mu1_star);
% L-S reduction at mu1_star
[D_raw,~] = cheb(N_ls);
r_ls = (mu1_star-R_in)/2*cos(pi*(0:N_ls)'/N_ls) + (mu1_star+R_in)/2;
D_ls = D_raw*2/(mu1_star-R_in);
% Define operators L1 and L2 corresponding to l1 and l2 on annulus with
% inner and outer radii R_in and mu1_star
L1_op = D_ls^2 + diag(1./r_ls)*D_ls - diag(l1^2./r_ls.^2);
L2_op = D_ls^2 + diag(1./r_ls)*D_ls - diag(l2^2./r_ls.^2);
% mu2_star = (k1)-th eigenvalue of -L1
[V1,E1] = eig(-L1_op(2:end-1,2:end-1)); [d1,idx1] = sort(real(diag(E1)));
[V2,E2] = eig(-L2_op(2:end-1,2:end-1)); [d2,idx2] = sort(real(diag(E2)));
mu2_star = d1(k1);
fprintf('  mu2_star=%.6f  d2(k2)=%.6f  diff=%.2e\n', mu2_star,d2(k2),abs(d1(k1)-d2(k2)));
u1_cheb = [0;V1(:,idx1(k1));0]; u2_cheb = [0;V2(:,idx2(k2));0];
[r_s,s_idx] = sort(r_ls);
u1_s = u1_cheb(s_idx); u2_s = u2_cheb(s_idx);
n1 = sqrt(2*pi*trapz(r_s,r_s.*u1_s.^2)); n2 = sqrt(2*pi*trapz(r_s,r_s.*u2_s.^2));
u1_s = u1_s/n1; u2_s = u2_s/n2; u1_cheb = u1_cheb/n1; u2_cheb = u2_cheb/n2;
% Coefficients in the amplitude equations
alpha40 = 2*pi*trapz(r_s,r_s.*u1_s.^4);
alpha04 = 2*pi*trapz(r_s,r_s.*u2_s.^4);
alpha22 = 2*pi*trapz(r_s,r_s.*u1_s.^2.*u2_s.^2);
u1p = D_ls(1,:)*u1_cheb; u2p = D_ls(1,:)*u2_cheb;
nu1 = 2*pi*mu1_star*u1p^2; nu2 = 2*pi*mu1_star*u2p^2;
fprintf('  alpha40=%.4f  alpha04=%.4f  alpha22=%.4f\n',alpha40,alpha04,alpha22);
fprintf('  nu1=%.4f  nu2=%.4f\n',nu1,nu2);
if l2==0, M_red=[3*alpha40,3*alpha22;6*alpha22,alpha04];
else,     M_red=[3*alpha40,6*alpha22;6*alpha22,3*alpha04]; end

% =========================================================================
% 3. Fixed-Domain Grid  (sigma in [0,1], always the same nodes)
% =========================================================================
[Ds_mat, sc] = cheb(Nr);   % Ds_mat is the differentiation matrix on [-1,1]
% Map Chebyshev [-1,1] -> sigma [0,1]:  sigma = (1 + s)/2  => d/dsigma = 2*d/ds
% sc(1)=+1 -> sigma=1 (outer), sc(end)=-1 -> sigma=0 (inner)
sigma_nodes = (1 + sc)/2;           % (Nr+1) x 1, in [0,1]
% du/dsigma = 2 * du/ds
D1s = 2*Ds_mat;                     % d/d_sigma on [0,1], size: (Nr+1) * (Nr+1)
D2s = D1s^2;                        % d^2/d_sigma^2, size: (Nr+1) * (Nr+1)
int_s  = 2:Nr;      % interior sigma indices (sigma=0 at end, sigma=1 at 1)
Nint_r = Nr-1;
phi    = linspace(0,2*pi,Nphi+1)'; phi(end)=[];
k_all  = wavenums(Nphi);            % Nphi x 1
n_dof  = Nphi*Nint_r;

% =========================================================================
% 4. Initial Guess via L-S Amplitudes
% =========================================================================
gamma_start = gamma_init + mu1_star - R_in;
gamma_max = gamma_final + mu1_star - R_in;
mu_tot = mu2_star + delta2_fixed;
gamma  = gamma_start;
% Parameter direction through the codimension-two point.
gamma_dir_base = mu1_star - R_in;
mu2_dir_base   = mu2_star;
if gamma_init ~= 0
    dmu2_dgamma = delta2_fixed / gamma_init;
else
    dmu2_dgamma = 0;
end
direction_switched = (switch_after_accepted <= 0);
if direction_switched
    gamma_dir_base = gamma;
    mu2_dir_base   = mu_tot;
    dmu2_dgamma    = 0;
end
% Compute L-S amplitudes for current delta1 = gamma_start
delta1_ls = gamma - (mu1_star - R_in);
rhs_red   = [delta2_fixed + nu1*delta1_ls; delta2_fixed + nu2*delta1_ls];
amps_sq   = M_red \ rhs_red;
if any(amps_sq < 0) && flip_guess == 1
    warning('L-S amplitudes are unphysical (negative). Flipping RHS to force a non-zero guess.');
    amps_sq = M_red \ (-rhs_red);
end
A1_ls = sqrt(max(0,amps_sq(1))); A2_ls = sqrt(max(0,amps_sq(2)));
fprintf('  L-S amps: A1=%.4e  A2=%.4e\n', A1_ls, A2_ls);
% Interpolate L-S modes onto sigma grid
% r = gamma*sigma + R_in
r_sigma = gamma*sigma_nodes + R_in;
u1_sigma = interp1(r_s, u1_s, r_sigma, 'pchip', 0)';   % 1 x (Nr+1)
u2_sigma = interp1(r_s, u2_s, r_sigma, 'pchip', 0)';
% Initial Guess from the Center Manifold Reduction
if l2==0
    U = 2*A1_ls*cos(l1*phi).*u1_sigma + A2_ls*u2_sigma;
else
    U = 2*A1_ls*cos(l1*phi).*u1_sigma + 2*A2_ls*cos(l2*phi).*u2_sigma;
end
% Enforce Dirichlet BCs on sigma grid
U(:,1)   = 0;   % sigma=1, outer BC (cheb index 1)
U(:,end) = 0;   % sigma=0, inner BC (cheb index Nr+1)
U_guess  = U;

% =========================================================================
% 5. QUADRATURE WEIGHTS for the phase condition
% =========================================================================
% Delta phi = 2pi/Nphi
dphi_w = 2*pi/Nphi;
% ri_s are the gamma*sigma_j + R_in
ri_s   = r_sigma(int_s)';       % Nint_r x 1, r-values at interior sigma nodes
si_s   = sigma_nodes(int_s)';   % Nint_r x 1, sigma values at interior nodes
[si_sorted, srt] = sort(si_s);
% Midpoint Rule: Delta sigma_j = (sigma_{j+1} - sigma_{j-1})/2
drw = zeros(Nint_r,1);
drw(1)   = (si_sorted(2)-si_sorted(1))/2;
drw(end) = (si_sorted(end)-si_sorted(end-1))/2;
for jj = 2:Nint_r-1
    drw(jj) = (si_sorted(jj+1)-si_sorted(jj-1))/2;
end
% Re-indexing back to Chebyshev order, where drw_full are the Delta sigma
drw_full = zeros(Nint_r,1); drw_full(srt) = drw;
% Weight per DOF (j-1)*Nphi + i:  (gamma*sigma_j + R_in) * gamma * dsigma_j * dphi
quad_weights = zeros(n_dof,1);
for j = 1:Nint_r
    % dA = (gamma*sigma + R_in) * gamma * Delta sigma * Delta phi
    wt = ri_s(j) * gamma * drw_full(j) * dphi_w;
    quad_weights((j-1)*Nphi + (1:Nphi)) = wt;
end

% =========================================================================
% 6. BUILD PRECONDITIONER
% =========================================================================
fprintf('Building preconditioner (type: %s)...\n', prec_type);
% Prevent parse errors
Lb0 = []; Ub0 = []; Pb0 = [];
Lb  = []; Ub  = []; Pb  = [];
% -----------------------------------------------
if strcmp(prec_type, 'laplacian')
    % A0 is the Laplacian on [0,1] x [0,2*pi] at reference gamma, minus delta*I.
    % In Fourier space for mode m:
    %   [A0]_m = D2s(int,int) + diag(1/r_ref)*D1s(int,int) delta_prec- m^2*gamma^2/r_ref^2 * I - delta*I
    % where r_ref = gamma*sigma + R_in evaluated at interior sigma nodes.
    % We factor this once and reuse throughout.
    % The shift -delta makes A0 negative definite and invertible even at eigenvalues.
    r_ref    = gamma*sigma_nodes + R_in;     % (Nr+1) x 1
    ri_ref   = r_ref(int_s)';               % Nint_r x 1
    Lrad_ref = D2s(int_s,int_s) + diag(1./ri_ref)*D1s(int_s,int_s);
    Lb0 = cell(Nphi,1); Ub0 = cell(Nphi,1); Pb0 = cell(Nphi,1);
    for mi = 1:Nphi
        m_i  = k_all(mi);
        A0m  = Lrad_ref - diag(m_i^2 * gamma^2 ./ ri_ref.^2) - delta_prec*eye(Nint_r);
        [Lb0{mi}, Ub0{mi}, Pb0{mi}] = lu(A0m);
    end
    fprintf('  Laplacian preconditioner: %d blocks of %dx%d, delta=%.2e\n', ...
            Nphi, Nint_r, Nint_r, delta_prec);
    P_inv = @(v) apply_block_prec(v, Lb0, Ub0, Pb0, Nphi, Nint_r);
else  % 'block': Fourier-block LU rebuilt each Newton step (current default)
    Llin_int = D2s(int_s,int_s) + diag(1./ri_s)*D1s(int_s,int_s);
    [Lb, Ub, Pb] = build_blocks_gamma(U, mu_tot, gamma, Llin_int, ri_s, ...
                                       int_s, Nint_r, Nphi, k_all);
    P_inv = @(v) apply_block_prec(v, Lb, Ub, Pb, Nphi, Nint_r);
    fprintf('  Block preconditioner: %d blocks of %dx%d (rebuilt each iter)\n', ...
            Nphi, Nint_r, Nint_r);
end

% =========================================================================
% 7. NEWTON-GMRES (Initial Anchor Solve)
% =========================================================================
fprintf('\nNewton-GMRES (fixed-domain, secant continuation):\n');
% Anchor point: Solve at initial gamma to get the starting state
[U, gamma, omega, conv] = newton_corrector( ...
    U, gamma, omega, mu_tot, gamma, 0, R_in, Nr, Nphi, int_s, Nint_r, n_dof, ...
    D1s, D2s, sigma_nodes, k_all, quad_weights, si_s, drw_full, dphi_w, ...
    zeros(n_dof,1), 0, 0, U, ...
    gmres_tol, scale, prec_type, max_newton, newton_tol, delta_prec, omega_thres, l1);
if conv, fprintf('  Converged!\n'); else, error('Anchor solve failed.'); end

% =========================================================================
% 8. SECANT CONTINUATION
% =========================================================================
fprintf('\n=== Secant Continuation ===\n');
branch_gamma = gamma; branch_omega = omega; branch_normU = max(abs(U(:))); branch_Us = {U};
all_ris = {ri_s};      % Initialize with the first anchor point's radii
all_qws = {quad_weights}; % Initialize with the first anchor point's weights
U_prev1 = U; gamma_prev1 = gamma;
% establish a small step to define the first direction
U_prev2 = U; gamma_prev2 = gamma - 1e-4;
step_count = 0;
accepted_count = 0;
arc_step = gamma_step;
%%
gamma_final     = 800e-1;
gamma_max = gamma_final + mu1_star - R_in;
while gamma < gamma_max && step_count < max_step
    step_count = step_count + 1;
    fprintf('\n--- Continuation step %d ---\n', step_count);
    % Switch from the initial parameter direction to pure mu1.
    if ~direction_switched && accepted_count >= switch_after_accepted
        mu_tot = mu2_dir_base + dmu2_dgamma * (gamma - gamma_dir_base);
        mu2_dir_base = mu_tot;
        gamma_dir_base = gamma;
        dmu2_dgamma = 0;
        direction_switched = true;
        U_prev1 = U; gamma_prev1 = gamma;
        U_prev2 = U; gamma_prev2 = gamma - 1e-4;
        fprintf('  Switching to pure mu1 continuation; mu2 frozen at %.9f.\n', mu_tot);
    end
    % Estimating the tangent vector (Delta_U, Delta_gamma)
    dU_sec = U_prev1(:,int_s) - U_prev2(:,int_s);
    dg_sec = gamma_prev1 - gamma_prev2;
    % Weighted L^2 Norm of the tangent vector
    t_norm = sqrt(sum(dU_sec(:).^2 .* quad_weights) + dg_sec^2);
    % Unit tangent vector
    tang_U = dU_sec(:) / t_norm;
    tang_g = dg_sec / t_norm;
    % Predictor step
    U_pred = U_prev1;
    U_pred(:,int_s) = U_prev1(:,int_s) + arc_step * reshape(tang_U, Nphi, Nint_r);
    gamma_pred = gamma_prev1 + arc_step * tang_g;
    % Corrector solve
    [U_new, gamma_new, omega_new, conv] = newton_corrector( ...
        U_pred, gamma_pred, omega, mu2_dir_base, gamma_dir_base, dmu2_dgamma, R_in, Nr, Nphi, int_s, ...
        Nint_r, n_dof, D1s, D2s, sigma_nodes, k_all, quad_weights, ...
        si_s, drw_full, dphi_w, tang_U, tang_g, arc_step, ...
        U_prev1, gmres_tol, scale, prec_type, max_newton, newton_tol, ...
        delta_prec, omega_thres, l1);
    if conv
        U_prev2 = U_prev1;
        gamma_prev2 = gamma_prev1;
        U_prev1 = U_new;
        gamma_prev1 = gamma_new;
        % Gradually allow step size to grow back if it was halved
        if arc_step < gamma_step
            arc_step = min(arc_step * 1.1, gamma_step);
        end
        % Update the active state variables
        U = U_new;
        gamma = gamma_new;
        omega = omega_new;
        mu_tot = mu2_dir_base + dmu2_dgamma * (gamma - gamma_dir_base);
        accepted_count = accepted_count + 1;
        % Geometry Updates
        % Synchronize radii and weights with the newly converged gamma
        ri_s = gamma * si_s + R_in;
        for j = 1:Nint_r
            wt = ri_s(j) * gamma * drw_full(j) * dphi_w;
            quad_weights((j-1)*Nphi + (1:Nphi)) = wt;
        end
        % Data Recording
        branch_gamma(end+1) = gamma;
        branch_omega(end+1) = omega;
        branch_normU(end+1) = max(abs(U(:)));
        branch_Us{end+1}    = U;
        all_ris{end+1}      = ri_s;
        all_qws{end+1}      = quad_weights;
        fprintf('  Converged: gamma=%.5f  mu1=%.6f  ||U||=%.4e  omega=%.4e\n', ...
                gamma, R_in+gamma, branch_normU(end), omega);
    else
        % Failure Handling
        fprintf('  Corrector did not converge. Halving step.\n');
        arc_step = arc_step / 2;
        if arc_step < 1e-6, break; end
    end
end

%% =========================================================================
% 9. Save Generated Data
% =========================================================================

if save_data
    save('generated_data.mat','-v7.3');
end
end  % main

% =========================================================================
%  RESIDUAL  (fixed domain, analytical gamma^2 scaling)
% =========================================================================
function [R, Us, Upp, Up] = residual_fixed(U, mu2, omega, gamma, R_in, D1s, D2s, sigma_nodes, Nphi)
    Nr   = size(U,2)-1;
    r_s  = gamma*sigma_nodes + R_in;
    Rm   = repmat(r_s', size(U,1), 1);
    Us  = (D1s * U')';
    Uss = (D2s * U')';
    k   = wavenums(Nphi);
    Upp = real(ifft((-k.^2).*fft(U,[],1),[],1));
    Up  = real(ifft((1i*k).*fft(U,[],1),[],1));
    % PDE multiplied by gamma^2 to keep it well-conditioned
    R = Uss ...
      + (gamma ./ Rm) .* Us ...
      + (gamma^2 ./ Rm.^2) .* Upp ...
      + mu2 * gamma^2 * U ...
      - gamma^2 * U.^3 ...
      + omega * gamma^2 * Up;
    R(:,1) = 0; R(:,end) = 0; % Boundary Conditions
end

% =========================================================================
%  ANALYTICAL JACOBIAN ACTION  dF/dU * delta_U
% =========================================================================
function JdU = jacobian_action(dU, U, mu2, omega, gamma, R_in, D1s, D2s, sigma_nodes, Nphi)
    r_s = gamma*sigma_nodes + R_in;
    Rm  = repmat(r_s', size(dU,1), 1);
    dUs  = (D1s * dU')';
    dUss = (D2s * dU')';
    k    = wavenums(Nphi);
    dUpp = real(ifft((-k.^2).*fft(dU,[],1),[],1));
    dUp  = real(ifft((1i*k).*fft(dU,[],1),[],1));
    % Linearization of the R function above
    JdU = dUss ...
        + (gamma ./ Rm) .* dUs ...
        + (gamma^2 ./ Rm.^2) .* dUpp ...
        + mu2 * gamma^2 * dU ...
        - 3 * gamma^2 * (U.^2 .* dU) ...
        + omega * gamma^2 * dUp;
    JdU(:,1) = 0; JdU(:,end) = 0;
end

% =========================================================================
%  ANALYTICAL dF/dgamma
% =========================================================================
function dFdg_int = get_dFdg(U, Us, Upp, Up, mu_tot, dmu2_dgamma, omega, gamma, R_in, sigma_nodes, int_s, Nphi)
    rv = gamma * sigma_nodes + R_in;
    Rm = repmat(rv', Nphi, 1);
    % Differentiating R w\.r.t gamma: dr/dgamma = sigma
    term1_g = (R_in ./ Rm.^2) .* Us;
    term2_g = (2 * gamma * R_in ./ Rm.^3) .* Upp;
    term3_g = (2 * gamma * mu_tot .* U) + (gamma^2 * dmu2_dgamma .* U) - (2 * gamma .* U.^3) + (2 * gamma * omega .* Up);
    dFdg_full = term1_g + term2_g + term3_g;
    dFdg_int = dFdg_full(:, int_s);
end

% =========================================================================
%  BORDERED MATVEC (Synchronized Scaling)
% =========================================================================
function Jv = bordered_matvec_3(w, U, mu2, omega, gamma, R_in, ...
               D1s, D2s, sigma_nodes, Nphi, Nr, int_s, ...
               dFdomega_int, dFdgamma_int, w_phase, ...
               tang_U, tang_gamma, quad_weights, have_tangent, scale)
    Nint_r = length(int_s); n_dof = Nphi*Nint_r;
    dU_int  = w(1:n_dof);
    domega  = real(w(n_dof+1));
    dgamma  = real(w(n_dof+2));
    dU_full = zeros(Nphi, Nr+1);
    dU_full(:,int_s) = reshape(dU_int, Nphi, Nint_r);
    % 1. Action of PDE Jacobian
    JdU_full = jacobian_action(dU_full, U, mu2, omega, gamma, R_in, D1s, D2s, sigma_nodes, Nphi);
    % 2. PDE Row: combine with dF/domega and dF/dgamma
    % Scale domega by 'scale' to match the psi_row scaling
    Jv_pde = JdU_full(:,int_s);
    Jv_pde = Jv_pde(:) + (scale * domega) * dFdomega_int(:) + dgamma * dFdgamma_int(:);
    inv_area = 1.0 / sum(quad_weights(:));
    % 3. Phase Row Action (multiplied by scale)
    psi_row = scale * sum(dU_int .* w_phase) * inv_area;
    % 4. Secant Row Action
    if have_tangent
        sec_row = (sum(dU_int .* tang_U .* quad_weights(:)) + dgamma * tang_gamma) * inv_area;
    else
        sec_row = dgamma * inv_area;
    end
    Jv = [Jv_pde; psi_row; sec_row];
end

% =========================================================================
%  NEWTON CORRECTOR
% =========================================================================
function [U, gamma, omega, converged] = newton_corrector( ...
    U, gamma, omega, mu2_dir_base, gamma_dir_base, dmu2_dgamma, R_in, Nr, Nphi, ...
    int_s, Nint_r, n_dof, D1s, D2s, sigma_nodes, k_all, ...
    quad_weights, si_s, drw_full, dphi_w, ...
    tang_U, tang_gamma, arc_step, U_ref, ...
    gmres_tol, scale, prec_type, max_newton, newton_tol, delta_prec, ...
    omega_thres, l1)
    converged = false; err_prev = Inf;
    k_spec = wavenums(Nphi);
    gamma_init_step = gamma;
    dUref_dphi = real(ifft((1i*k_spec).*fft(U_ref,[],1),[],1));
    dUref_int  = dUref_dphi(:, int_s);
    w_phase    = dUref_int(:) .* quad_weights(:);
    inv_area   = 1.0 / sum(quad_weights(:));
    for iter = 1:max_newton
        mu_tot = mu2_dir_base + dmu2_dgamma * (gamma - gamma_dir_base);
        % ... [Residual calculation: F_full, res_vec, psi_val] ...
        [F_full, Us, Upp, Up] = residual_fixed(U, mu_tot, omega, gamma, R_in, D1s, D2s, sigma_nodes, Nphi);
        F_int = F_full(:, int_s);
        res_vec = reshape(F_int, [], 1);
        err = norm(res_vec, inf);
        diff_U = U(:, int_s) - U_ref(:, int_s);
        psi_val = sum(diff_U(:) .* w_phase);
        % secant vs fixed gamma
        if tang_gamma == 0 && arc_step == 0
            sec_val = (gamma - gamma_init_step);
            have_tang = false;
        else
            sec_val = sum(diff_U(:) .* tang_U .* quad_weights(:)) + (gamma - gamma_init_step)*tang_gamma - arc_step;
            have_tang = true;
        end
        fprintf('  iter %2d: ||F||=%.3e |psi|=%.3e |sec|=%.3e omega=%.3e gamma=%.5f\n', ...
                iter, err, abs(psi_val), abs(sec_val), omega, gamma);
        if err < newton_tol && abs(psi_val) < newton_tol*100 && abs(sec_val) < newton_tol*100
            converged = true; break;
        end
        % Columns
        dFdg_int = get_dFdg(U, Us, Upp, Up, mu_tot, dmu2_dgamma, omega, gamma, R_in, sigma_nodes, int_s, Nphi);
        dFdo_int = (gamma^2) * Up(:, int_s);
        % RHS normalized for the linear solver
        rhs_aug = -[res_vec; scale * psi_val * inv_area; sec_val * inv_area];
        % --- Inside the Newton Loop, replace the old Preconditioner block ---
        if strcmp(prec_type, 'laplacian')
            % Laplacian Preconditioner
            if iter == 1
                r_ref = gamma * sigma_nodes + R_in;
                ri_ref = r_ref(int_s)';
                Lrad_ref = D2s(int_s,int_s) + diag(1./ri_ref)*D1s(int_s,int_s);
                Lb0 = cell(Nphi,1); Ub0 = cell(Nphi,1); Pb0 = cell(Nphi,1);
                for mi = 1:Nphi
                    m_val = k_all(mi);
                    A0m = Lrad_ref - diag(m_val^2 * gamma^2 ./ ri_ref.^2) - delta_prec*eye(Nint_r);
                    [Lb0{mi}, Ub0{mi}, Pb0{mi}] = lu(A0m);
                end
            end
            % Apply the pre-factored Laplacian blocks
            P_inv_sub = @(v) apply_block_prec(v, Lb0, Ub0, Pb0, Nphi, Nint_r);
        else
            % Block Fourier Preconditioner
            ri_c = (gamma*sigma_nodes(int_s) + R_in)';
            Llin_c = D2s(int_s,int_s) + diag(1./ri_c)*D1s(int_s,int_s);
            [Lb, Ub, Pb] = build_blocks_gamma(U, mu_tot, gamma, Llin_c, ri_c, int_s, Nint_r, Nphi, k_all);
            P_inv_sub = @(v) apply_block_prec(v, Lb, Ub, Pb, Nphi, Nint_r);
        end
        % Define the augmented preconditioner P3 using the selected P_inv_sub
        P3 = @(v) [P_inv_sub(v(1:n_dof)); v(end-1); v(end)];
        Jv_fun = @(w) bordered_matvec_3(w, U, mu_tot, omega, gamma, R_in, ...
                         D1s, D2s, sigma_nodes, Nphi, Nr, int_s, ...
                         dFdo_int, dFdg_int, w_phase, tang_U, tang_gamma, ...
                         quad_weights, have_tang, scale);
        [dw, flag, relres, ~, rv] = gmres(@(w) P3(Jv_fun(w)), P3(rhs_aug), 400, gmres_tol, 5);
        fprintf('    GMRES: flag=%d relres=%.2e mv=%d\n', flag, relres, length(rv)-1);
        % Calculate proposed omega
        proposed_omega = omega + dw(n_dof+1);
        if abs(proposed_omega) > omega_thres
            % Calculate how much we need to scale the WHOLE step to land exactly on the limit
            dist_to_limit = sign(dw(n_dof+1)) * omega_thres - omega;
            scaling_factor = abs(dist_to_limit / dw(n_dof+1));
            % Scale the entire update vector
            dw = dw * scaling_factor;
            fprintf('  [Smart Cap] Scaling Newton step by %.3f to respect omega limit\n', scaling_factor);
        end
        % Now apply updates safely
        U(:, int_s) = U(:, int_s) + reshape(dw(1:n_dof), Nphi, Nint_r);
        U(:, [1, end]) = 0;
        omega = omega + dw(n_dof+1);
        gamma = max(gamma + dw(n_dof+2), 1e-6);
        % After Newton updates gamma, ensure it doesn't drift if in Fixed Mode
        if ~have_tang
            gamma = gamma_init_step; % Strictly hold the new gamma if jumping
        end
        % Convergence checks
        if abs(err - err_prev) / max(err, 1e-15) < 1e-14, break; end
        err_prev = err;
    end
end

% =========================================================================
%  PRECONDITIONER HELPER (handles both prec types for P3_inv)
% =========================================================================
function v_out = apply_block_prec_passthrough(v_pde, Lb, Ub, Pb, Nphi, Nint_r, ...
                                               prec_type, Lb0, Ub0, Pb0)
% Apply the chosen preconditioner to v_pde (n_dof x 1).
    if strcmp(prec_type,'laplacian')
        v_out = apply_block_prec([v_pde; 0], Lb0, Ub0, Pb0, Nphi, Nint_r);
        v_out = v_out(1:end-1);
    else
        v_out = apply_block_prec([v_pde; 0], Lb, Ub, Pb, Nphi, Nint_r);
        v_out = v_out(1:end-1);
    end
end

% =========================================================================
%  SHARED SUBFUNCTIONS
% =========================================================================
function [Lb,Ub,Pb] = build_blocks_gamma(U, mu, gamma, Llin_int, ri, ...
                                          int_s, Nint_r, Nphi, k_all)
% Fourier-block LU preconditioner for the fixed-domain formulation.
% Each mode-m block: A_m = Llin_int - m^2*gamma^2/r^2 + mu*gamma^2 - 3*gamma^2*<U^2>_phi
    Umean2 = mean(U(:,int_s).^2, 1)';    % Nint_r x 1
    Abase  = Llin_int + mu*gamma^2*eye(Nint_r) - 3*gamma^2*diag(Umean2);
    Lb=cell(Nphi,1); Ub=cell(Nphi,1); Pb=cell(Nphi,1);
    for mi=1:Nphi
        m  = k_all(mi);
        Am = Abase - diag(m^2*gamma^2./ri.^2);
        [Lb{mi},Ub{mi},Pb{mi}] = lu(Am);
    end
end
function v_out = apply_block_prec(v_in, Lb, Ub, Pb, Nphi, Nint_r)
% Apply P^{-1}: FFT over phi, solve each radial block, IFFT.
    n_dof   = Nphi*Nint_r;
    v_pde   = v_in(1:n_dof);
    v_phase = v_in(end);
    V  = reshape(v_pde, Nphi, Nint_r);
    Vf = fft(V, [], 1);
    Xf = zeros(Nphi, Nint_r);
    for mi = 1:Nphi
        Xf(mi,:) = (Ub{mi}\(Lb{mi}\(Pb{mi}*Vf(mi,:).'))).';
    end
    X = real(ifft(Xf,[],1));
    v_out = [X(:); v_phase];
end
function k = wavenums(N)
    k = [0:N/2-1, 0, -N/2+1:-1]';
end
function [D,x] = cheb(N)
    x = cos(pi*(0:N)/N)';
    c = [2;ones(N-1,1);2].*(-1).^(0:N)';
    X = repmat(x,1,N+1); dX = X-X';
    D = (c*(1./c)')./(dX+eye(N+1)); D = D-diag(sum(D,2));
end
function c = redblue(m)
    r=[linspace(0,1,m/2),ones(1,m/2)]';
    g=[linspace(0,1,m/2),linspace(1,0,m/2)]';
    b=[ones(1,m/2),linspace(1,0,m/2)]';
    c=[r,g,b];
end
