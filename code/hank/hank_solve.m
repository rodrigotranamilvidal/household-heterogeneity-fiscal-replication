function Th = hank_solve(A, B, C, D, S)
% HANK_SOLVE  Impulse responses of the observables of a HANK model at one parameter point, by the reduced sequence-space solution.
%   A, B, C: first-order matrices of the dynamic equations at the steady state (leads, current, lags); D: shock matrix.
%   S: structure with the model (S.M, S.oo, S.opt), the household replacement rows (S.repl, S.inp), the observables (S.iobs),
%   the horizon (S.T), the parameter names and values (S.pnames, S.x0) and the reduced structure (S.red, from reduced_structure.m).
%   Th: T x observables x shocks, responses to one-standard-deviation shocks.
Th = solve_reduced(A, B, C, D, S);
end

function X = woodbury(A, B, C, rhs, rows, vars, scal, inp, repl, T)
% Stacked system A x(t-1) + B x(t) + C x(t+1) = rhs(t) with household rows. The banded part is
% solved period by period (backward elimination, forward substitution); the household responses
% enter through a dense system of size (replaced rows) x T. If the recursion meets an
% ill-conditioned block, a sparse LU with pivoting is used instead.
m = size(B, 1); R = numel(rows); t = (0:T-1)';
for a = 1:R, r = rows(a); A(r, :) = 0; C(r, :) = 0; B(r, :) = 0; B(r, vars(a)) = scal(a); end
Si = zeros(m, m, T); P = zeros(m, m, T); ok = true;
Sk = B;
for k = T:-1:1
    if k < T, Sk = B + C * P(:, :, k+1); end
    if rcond(Sk) < 1e-13, ok = false; break, end
    Si(:, :, k) = inv(Sk); P(:, :, k) = -Si(:, :, k) * A;
end
if ok
    slv = @(b) btsolve(Si, P, C, b, m, T);
else
    e = ones(T, 1);
    K = kron(speye(T), sparse(B)) + kron(spdiags(e, -1, T, T), sparse(A)) + kron(spdiags(e, 1, T, T), sparse(C));
    [L, U, Pp, Q, W] = lu(K);
    slv = @(b) Q * (U \ (L \ (Pp * (W \ b))));
end
erow = reshape(t * m + rows(:)', [], 1); scol = reshape(t * m + inp(:)', [], 1);
Jbig = zeros(R*T, numel(inp)*T);
for a = 1:R, for b = 1:numel(inp), Jbig((a-1)*T+1:a*T, (b-1)*T+1:b*T) = repl(a).J{b}(1:T, 1:T); end, end
G = zeros(numel(scol), numel(erow));
for a = 1:300:numel(erow)
    idx = a:min(a+299, numel(erow)); bb = zeros(m*T, numel(idx)); bb(sub2ind(size(bb), erow(idx), (1:numel(idx))')) = 1;
    sol = slv(bb); G(:, idx) = sol(scol, :);
end
X0 = slv(rhs);
Yh = (eye(numel(erow)) - Jbig * G) \ (Jbig * X0(scol, :));
bb = zeros(m*T, size(rhs, 2)); bb(erow, :) = Yh;
X = X0 + slv(bb);
end

function x = btsolve(Si, P, C, b, m, T)
k = size(b, 2);
r = permute(reshape(b, m, T, k), [1 3 2]);
q = Si(:, :, T) * r(:, :, T); r(:, :, T) = q;
for t = T-1:-1:1
    q = Si(:, :, t) * (r(:, :, t) - C * q); r(:, :, t) = q;
end
for t = 2:T
    r(:, :, t) = r(:, :, t) + P(:, :, t) * r(:, :, t-1);
end
x = reshape(permute(r, [1 3 2]), m*T, k);
end

function Th = solve_full(A, B, C, D, S)
n = size(B, 1); T = S.T; ns = size(D, 2);
rhs = zeros(n*T, ns); rhs(1:n, :) = -D;
X = woodbury(A, B, C, rhs, [S.repl.row], [S.repl.var], [S.repl.scale], S.inp, S.repl, T);
X = reshape(X, n, T, ns);
Th = permute(X(S.iobs, :, :), [2 1 3]);
end

function Th = solve_reduced(A, B, C, D, S)
R = S.red; T = S.T; ns = size(D, 2); n = R.n;
X = zeros(n, T + 2, ns);                       % columns 1 and T+2 are the zero boundary values
in = 2:T+1;
% 1. exogenous processes: known paths
ne = numel(R.exo_var); Xe = zeros(ne, ns, T + 2);
for q = 1:ne
    v = R.exo_var(q); e = R.exo_eq(q);
    Xe(q, :, 2) = -D(e, :) / B(e, v); rho = -A(e, v) / B(e, v);
    for t = 3:T+1, Xe(q, :, t) = rho * Xe(q, :, t-1); end
end
X(R.exo_var, :, :) = permute(Xe, [1 3 2]);
% 2. core: static variables eliminated by projecting the equations on the complement of their columns
eq = R.eq; sv = R.stat_var; dv = R.dyn_var;
Bs = B(eq, sv);
[Q, Rq] = qr(Bs);
ks = numel(sv);
if ks > 0, assert(min(abs(diag(Rq))) > 1e-10 * max(abs(diag(Rq))), 'static block is singular'); end
N = Q(:, ks+1:end)';
Ae = A(eq, :); Be = B(eq, :); Ce = C(eq, :); De = D(eq, :);
ev = R.exo_var; ne_ = numel(eq);
rest = Ae(:, ev) * reshape(Xe(:, :, 1:T), numel(ev), []) + Be(:, ev) * reshape(Xe(:, :, 2:T+1), numel(ev), []) + Ce(:, ev) * reshape(Xe(:, :, 3:T+2), numel(ev), []);
rest = permute(reshape(rest, ne_, ns, T), [1 3 2]);      % contribution of the known paths to each equation
rest(:, 1, :) = rest(:, 1, :) + reshape(De, numel(eq), 1, ns);
nr = size(N, 1); nrep = numel(S.repl); m = nr + nrep;
assert(m == numel(dv), 'reduced system is not square');
Ar = [N * Ae(:, dv); zeros(nrep, m)]; Br = [N * Be(:, dv); zeros(nrep, m)]; Cr = [N * Ce(:, dv); zeros(nrep, m)];
rhs = zeros(m, T, ns);
for s = 1:ns, rhs(1:nr, :, s) = -N * rest(:, :, s); end
pos = zeros(n, 1); pos(dv) = 1:m;
Z = woodbury(Ar, Br, Cr, reshape(rhs, m*T, ns), nr + (1:nrep), pos([S.repl.var])', [S.repl.scale], pos(S.inp)', S.repl, T);
X(dv, in, :) = reshape(Z, m, T, ns);
% 3. static variables, from the same equations
if ks > 0
    Qs = Q(:, 1:ks)'; Rs = Rq(1:ks, :);
    for s = 1:ns
        r = Ae(:, dv) * X(dv, 1:T, s) + Be(:, dv) * X(dv, in, s) + Ce(:, dv) * X(dv, 3:T+2, s) + rest(:, :, s);
        X(sv, in, s) = -(Rs \ (Qs * r));
    end
end
% 4. definitions needed for the observables
dvv = R.def_var; de = R.def_eq; k = numel(dvv);
if k > 0
    e1 = ones(T, 1);
    Md = kron(speye(T), sparse(B(de, dvv))) + kron(spdiags(e1, -1, T, T), sparse(A(de, dvv))) + kron(spdiags(e1, 1, T, T), sparse(C(de, dvv)));
    rd = zeros(k*T, ns);
    for s = 1:ns
        r = A(de, :) * X(:, 1:T, s) + B(de, :) * X(:, in, s) + C(de, :) * X(:, 3:T+2, s);
        r(:, 1) = r(:, 1) + D(de, s);
        rd(:, s) = -r(:);
    end
    X(dvv, in, :) = reshape(Md \ rd, k, T, ns);
end
Th = permute(X(S.iobs, in, :), [2 1 3]);
end
