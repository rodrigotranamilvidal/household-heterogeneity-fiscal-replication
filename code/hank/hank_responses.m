function hank_responses(variant, T)
% HANK_RESPONSES  Impulse responses of the observables of a HANK (variant 'flex', 'calvo' or 'search') at its posterior-mean point.
%   hank_responses('flex')        T = 600 quarters (default)
%   hank_responses('calvo', T)
% Inputs: models/hank_<variant>.mod, parameters/hank_point.csv (posterior means, model hank_<variant>) and output/hank/household_<variant>.mat,
% written by code/hank/household_block.py (run it first).
% Output: output/hank/responses_hank_<variant>.mat, with Th (T x observables x shocks, one-standard-deviation shocks), varobs and shocks.
% Needs Dynare 7.2: the folder in the environment variable DYNARE_HOME.

if nargin < 2 || isempty(T), T = 600; end
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
dyn = getenv('DYNARE_HOME');
if ~isempty(dyn), addpath(fullfile(dyn, 'matlab')); end
assert(exist('dynare', 'file') == 2, 'Dynare is not on the MATLAB path: set DYNARE_HOME to its folder');
addpath(fileparts(mfilename('fullpath')));

H = load(fullfile(root, 'output', 'hank', ['household_' variant '.mat']));
P = read_point(fullfile(root, 'parameters', 'hank_point.csv'), ['hank_' variant]);

% ---- model at the point: parameter values, then the household values, written before the model block
over = assignments(P.names, P.values);
if strcmp(variant, 'search')
    over = [over sprintf('LAME_SS = %.15g;\nXIU_SS = %.15g;\nSHH_SS = %.15g;\nPSI_H = %.15g;\nPROF_H = %.15g;\nSHARE_H = %.15g;\n', ...
        H.ss_LamE, H.ss_XiU, H.ss_Shh, H.psi, H.PROF_H, H.SHARE_H)];
else
    over = [over sprintf('LAMU_SS = %.15g;\nPSI_H = %.15g;\nPROF_H = %.15g;\n', H.LamU, H.psi, H.PROF_H)];
end
raw = fileread(fullfile(root, 'models', ['hank_' variant '.mod']));
k = regexp(raw, '(?m)^\s*model\s*;', 'once');
raw = [raw(1:k-1) over raw(k:end) sprintf('\nsteady;\n')];
wd = fullfile(root, 'output', 'hank', ['work_hank_' variant]);
if ~exist(wd, 'dir'), mkdir(wd); end
fid = fopen(fullfile(wd, 'HANKV.mod'), 'w'); fwrite(fid, raw); fclose(fid);
here = pwd; cd(wd); c = onCleanup(@() cd(here));
evalin('base', 'clear oo_ M_ options_');
evalc('dynare HANKV nolog');
M = evalin('base', 'M_'); oo = evalin('base', 'oo_'); opt = evalin('base', 'options_');

% ---- steady state, first-order matrices and shock matrix at the point
n = M.endo_nbr; names = cellstr(M.endo_names); ix = @(v) find(strcmp(names, v));
[ys, params, info] = evaluate_steady_state(oo.steady_state, [oo.exo_steady_state; oo.exo_det_steady_state], M, opt, true);
assert(~info(1), 'the steady state does not exist at the point parameters');
g1 = feval([M.fname '.dynamic_g1'], [ys; ys; ys], zeros(M.exo_nbr, 1), params, ys, ...
    M.dynamic_g1_sparse_rowval, M.dynamic_g1_sparse_colval, M.dynamic_g1_sparse_colptr);
A = full(g1(:, 1:n)); B = full(g1(:, n+1:2*n)); C = full(g1(:, 2*n+1:3*n));
D = full(g1(:, 3*n+1:end)) * diag(sqrt(diag(M.Sigma_e)));

% ---- household replacement rows (the household block replaces the aggregate equations of the lambda and consumption)
r_c = find(C(:, ix('lam')) ~= 0 & B(:, ix('R')) ~= 0 & B(:, ix('lam')) ~= 0);
if strcmp(variant, 'search')
    only = @(v) find(arrayfun(@(r) isequal(find(B(r, :)), ix(v)) && ~any(A(r, :)) && ~any(C(r, :)), 1:n));
    rows = {only('lam'), 'lam', 'LamE'; r_c, 'c', 'C'; only('XiU'), 'XiU', 'XiU'; only('Shh'), 'Shh', 'Shh'};
    scal = [H.ss_LamE, H.ss_C, 1, 1];
    inp = {'Rg', 'hRg'; 'yE', 'hyE'; 'yU', 'hyU'; 'X', 'hX'; 'sep', 'hsep'; 'find', 'hfind'; 'yEN', 'hyEN'; 'yUN', 'hyUN'};
else
    r_lam = find(B(:, ix('lam')) ~= 0 & ~any(A, 2) & ~any(C, 2) & sum(B ~= 0, 2) == 1);
    rows = {r_lam, 'lam', 'LamU'; r_c, 'c', 'C'}; scal = [H.LamU, H.C];
    inp = {'Rg', 'hRg'; 'y', 'hy'; 'X', 'hX'; 'yN', 'hyN'};
end
S.M = M; S.oo = oo; S.opt = opt; S.T = T; S.pnames = pnames_of(P.names); S.x0 = P.values(:);   % the point also sets the incidence pattern of the reduced system
for a = 1:size(rows, 1)
    assert(numel(rows{a, 1}) == 1, 'row of %s not identified', rows{a, 2});
    S.repl(a).row = rows{a, 1}; S.repl(a).var = ix(rows{a, 2}); S.repl(a).scale = scal(a);
    for b = 1:size(inp, 1), S.repl(a).J{b} = H.(['J_' rows{a, 3} '_' inp{b, 1}]); end
end
S.inp = cellfun(ix, inp(:, 2))';
S.iobs = cellfun(@(v) find(strcmp(names, v)), opt.varobs);
S.red = reduced_structure(S, names);

% ---- responses
Th = hank_solve(A, B, C, D, S);
assert(all(isfinite(Th(:))), 'non-finite responses');
assert(max(abs(Th(end-9:end, :, :)), [], 'all') <= 1e-3 * max(abs(Th), [], 'all'), 'the responses do not die out by the horizon');
R.Th = Th; R.varobs = opt.varobs(:)'; R.shocks = cellstr(M.exo_names)'; R.Hme = diag(M.H);
R.x = P.values(:); R.names = P.names(:);
save(fullfile(root, 'output', 'hank', ['responses_hank_' variant '.mat']), '-struct', 'R', '-v7');
fprintf('hank_responses %s: %d periods, %d observables, %d shocks\n', variant, T, numel(R.varobs), numel(R.shocks));
end

function s = assignments(names, values)
% MATLAB assignments of the point values; stderr of a shock is the parameter SIG_<shock>.
s = '';
for j = 1:numel(names)
    s = [s sprintf('%s = %.15g;\n', model_name(names{j}), values(j))]; %#ok<AGROW>
end
end

function nm = model_name(name)
nm = name;
if strncmp(name, 'stderr ', 7), nm = ['SIG_' strrep(name(8:end), 'eps_', '')]; end
end

function p = pnames_of(names)
p = cellfun(@model_name, names, 'UniformOutput', false);
end

function P = read_point(file, model)
% Rows of one model of a CSV with columns model, parameter, value (all rows when model is empty).
T = readtable(file, 'TextType', 'char', 'Delimiter', ',');
if isempty(model), sel = true(height(T), 1); else, sel = strcmp(cellstr(T.model), model); end
P.names = cellstr(T.parameter(sel)); P.values = T.value(sel);
end
