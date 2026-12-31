function R = reduced_structure(S, names)
% Classifies variables into: core (solved), static (substituted out), exogenous (known path) and
% definitions (computed afterwards). The incidence pattern is the UNION over several parameter
% vectors, so that an estimated parameter that happens to be zero at one point does not switch
% anything off.
M0 = S.M; n = M0.endo_nbr; rng(7);
iA = false(n); iB = false(n); iC = false(n); done = 0; tries = 0;
while done < 6 && tries < 60
    tries = tries + 1;
    x = S.x0 .* (1 + (done > 0) * 0.03 * randn(size(S.x0)));
    M = set_point(M0, S.pnames, x);
    [ys, params, info] = evaluate_steady_state(S.oo.steady_state, [S.oo.exo_steady_state; S.oo.exo_det_steady_state], M, S.opt, true);
    if info(1), continue, end
    [A, B, C] = jac(M, ys, params);
    iA = iA | A ~= 0; iB = iB | B ~= 0; iC = iC | C ~= 0; done = done + 1;
end
assert(done > 1, 'could not evaluate the model at enough points to classify the variables');
inc = iA | iB | iC;
rrows = [S.repl.row];
for a = 1:numel(S.repl)
    r = S.repl(a).row; inc(r, :) = false; iA(r, :) = false; iC(r, :) = false; inc(r, [S.repl(a).var S.inp]) = true;
end
eq = true(n, 1); va = true(n, 1); owner = zeros(n, 1);
protect = false(n, 1); protect(rrows) = true;
changed = true;
while changed
    changed = false;
    for v = find(va)'
        e = find(eq & inc(:, v));
        if numel(e) == 1 && ~protect(e) && iB(e, v)
            eq(e) = false; va(v) = false; owner(v) = e; changed = true;
        end
    end
end
% definitions needed for the observables
need = false(n, 1); todo = S.iobs(~va(S.iobs)); todo = todo(:)';
while ~isempty(todo)
    v = todo(1); todo(1) = [];
    if need(v), continue, end
    need(v) = true;
    w = find(inc(owner(v), :)); todo = [todo w(~va(w)' & ~need(w)')]; %#ok<AGROW>
end
R.def_var = find(need); R.def_eq = owner(R.def_var);
% exogenous autoregressive processes: their equation involves only themselves
ex = false(n, 1); ex_eq = zeros(n, 1);
for v = find(va)'
    e = find(eq & iB(:, v) & sum(inc, 2) == 1);
    if numel(e) == 1 && ~protect(e) && ~any(iC(e, :)), ex(v) = true; ex_eq(v) = e; end
end
R.exo_var = find(ex); R.exo_eq = ex_eq(R.exo_var);
core_eq = eq; core_eq(R.exo_eq) = false;
core_var = va & ~ex;
% static variables: no lead or lag in the remaining equations, and not used by the household rows
st = core_var & ~any(iA(core_eq, :), 1)' & ~any(iC(core_eq, :), 1)';
st([S.inp(:); [S.repl.var]']) = false;
R.stat_var = find(st);
R.dyn_var = find(core_var & ~st);
R.eq = find(core_eq & ~protect);      % equations solved, other than the household rows
R.names = names; R.n = n;
end

function M = set_point(M0, pnames, x)
% Parameter values x (names pnames) written into the model structure M0.
M = M0; cn = cellstr(M.param_names);
for j = 1:numel(pnames)
    q = find(strcmp(cn, pnames{j}));
    assert(numel(q) == 1, 'parameter %s not in the model', pnames{j});
    M.params(q) = x(j);
end
end

function [A, B, C] = jac(M, ys, params)
n = M.endo_nbr;
g1 = feval([M.fname '.dynamic_g1'], [ys; ys; ys], zeros(M.exo_nbr, 1), params, ys, ...
    M.dynamic_g1_sparse_rowval, M.dynamic_g1_sparse_colval, M.dynamic_g1_sparse_colptr);
A = full(g1(:, 1:n)); B = full(g1(:, n+1:2*n)); C = full(g1(:, 2*n+1:3*n));
end
