function hank_steady_state(variant)
% HANK_STEADY_STATE  Steady state and first-order structure of the aggregate block of a HANK (variant 'flex', 'calvo' or 'search').
%   Dynare solves models/hank_<variant>.mod with the household block replaced by a representative household: profits and
%   the share of households without wealth are zero, and the marginal utility of the representative household (LAMU_SS; for the
%   search HANK also XIU_SS and SHH_SS, from the search surplus) is iterated to a fixed point. Government debt: DEBT_GDP of annual
%   GDP for flex and calvo; BG_SS_SEARCH for search (parameters/hank_calibration.csv). The search HANK takes the estimated
%   parameters of the RANK with search wages (parameters/rank_search_mode.csv) as its starting point, as its steady state depends on them.
%   The household block (code/hank/household_block.py) reads the output.
% Output: output/hank/aggregate_<variant>.mat (steady state ss, endogenous and exogenous names, the matrices of the dynamic
% equations g1 at the steady state, the covariance of the shocks and the parameter values).
% Needs Dynare 7.2: the folder in the environment variable DYNARE_HOME.

if nargin < 1, variant = 'flex'; end
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
dyn = getenv('DYNARE_HOME');
if ~isempty(dyn), addpath(fullfile(dyn, 'matlab')); end
assert(exist('dynare', 'file') == 2, 'Dynare is not on the MATLAB path: set DYNARE_HOME to its folder');

cal = read_point(fullfile(root, 'parameters', 'hank_calibration.csv'), '');
raw = fileread(fullfile(root, 'models', ['hank_' variant '.mod']));
wd = fullfile(root, 'output', 'hank', ['work_aggregate_' variant]);
if ~exist(wd, 'dir'), mkdir(wd); end

if strcmp(variant, 'search')
    mode = read_point(fullfile(root, 'parameters', 'rank_search_mode.csv'), 'rank_search');
    inputs = struct('PSI_H', 0, 'PROF_H', 0, 'SHARE_H', 0, 'LAME_SS', 1, 'XIU_SS', 0.9995, 'SHH_SS', 1.4);   % starting values
    for j = 1:numel(mode.names)
        if strncmp(mode.names{j}, 'stderr ', 7), continue, end       % shock sizes do not move the steady state
        inputs.(mode.names{j}) = mode.values(j);
    end
    inputs.BG_SS = cal.values(strcmp(cal.names, 'BG_SS_SEARCH'));
    [M, oo] = solve_ss(wd, raw, inputs);
    gdp = gdp_of(M, oo);
    for it = 1:20
        [M, oo] = solve_ss(wd, raw, inputs);
        new = representative_search(M, oo);
        gap = 0; f = fieldnames(new);
        for j = 1:numel(f)
            gap = max(gap, abs(new.(f{j}) / inputs.(f{j}) - 1)); inputs.(f{j}) = new.(f{j});
        end
        if gap < 1e-13, break, end
    end
else
    debt = cal.values(strcmp(cal.names, 'DEBT_GDP'));
    inputs = struct('PSI_H', 0, 'PROF_H', 0, 'LAMU_SS', 1);
    [M, oo] = solve_ss(wd, raw, inputs);
    gdp = gdp_of(M, oo);
    inputs.BG_SS = debt * 4 * gdp;
    for it = 1:20
        [M, oo] = solve_ss(wd, raw, inputs);
        new = 1 / exp(oo.steady_state(strcmp(cellstr(M.endo_names), 'c')));   % lambda^U of the representative household
        gap = abs(new / inputs.LAMU_SS - 1); inputs.LAMU_SS = new;
        if gap < 1e-13, break, end
    end
end
assert(gap < 1e-13, 'representative household: no fixed point (%.1e)', gap);
assert(abs(gdp_of(M, oo) - gdp) < 1e-10 * gdp, 'GDP depends on the debt or on the household values');

n = M.endo_nbr; ys = oo.steady_state;
here = pwd; cd(wd); c = onCleanup(@() cd(here));
g1 = feval([M.fname '.dynamic_g1'], [ys; ys; ys], zeros(M.exo_nbr, 1), M.params, ys, ...
    M.dynamic_g1_sparse_rowval, M.dynamic_g1_sparse_colval, M.dynamic_g1_sparse_colptr);
out.g1 = full(g1); out.n = n; out.ss = ys;
out.endo_names = char(M.endo_names); out.exo_names = char(M.exo_names);
out.param_names = char(M.param_names); out.params = M.params; out.Sigma_e = M.Sigma_e;
save(fullfile(root, 'output', 'hank', ['aggregate_' variant '.mat']), '-struct', 'out', '-v7');
fprintf('hank_steady_state %s: %d variables, BG_SS = %.6f, GDP %.5f\n', variant, n, inputs.BG_SS, gdp);
end

function [M, oo] = solve_ss(wd, raw, inputs)
% Dynare steady state of the model with the given parameter values written before the model block.
f = fieldnames(inputs); over = '';
for j = 1:numel(f)
    over = [over sprintf('%s = %.15g;\n', f{j}, inputs.(f{j}))]; %#ok<AGROW>
end
k = regexp(raw, '(?m)^\s*model\s*;', 'once');
txt = [raw(1:k-1) over raw(k:end) sprintf('\nsteady;\n')];
fid = fopen(fullfile(wd, 'AGG.mod'), 'w'); fwrite(fid, txt); fclose(fid);
here = pwd; cd(wd); c = onCleanup(@() cd(here));
evalin('base', 'clear oo_ M_ options_'); evalc('dynare AGG noclearall nolog');
M = evalin('base', 'M_'); oo = evalin('base', 'oo_');
for j = 1:numel(f)     % an input that the steady-state block recomputes would be ignored silently
    got = M.params(strcmp(cellstr(M.param_names), f{j}));
    assert(abs(got - inputs.(f{j})) <= 1e-12 * max(1, abs(got)), 'input %s is overwritten by the model (%.6g, not %.6g)', f{j}, got, inputs.(f{j}));
end
end

function y = gdp_of(M, oo)
nm = cellstr(M.endo_names);
y = exp(oo.steady_state(strcmp(nm, 'pY')) + oo.steady_state(strcmp(nm, 'y')));
end

function P = read_point(file, model)
% Reads a CSV with the columns given by its header and keeps the rows of one model (all rows when model is empty).
% Returns names (cell column) and values (column).
T = readtable(file, 'TextType', 'char', 'Delimiter', ',');
if isempty(model)
    sel = true(height(T), 1);
    P.names = cellstr(T.parameter); P.values = T.value;
else
    sel = strcmp(cellstr(T.model), model);
    P.names = cellstr(T.parameter(sel)); P.values = T.value(sel);
end
end

function new = representative_search(M, oo)
% Values of the representative household of the search HANK: marginal utility of the employed, the union's discount factor and
% the surplus from employment, in the steady state of the aggregate block.
nm = cellstr(M.endo_names); pn = cellstr(M.param_names);
v = @(x) exp(oo.steady_state(strcmp(nm, x))); p = @(x) M.params(strcmp(pn, x));
new.LAME_SS = 1 / v('c');
new.XIU_SS = p('BETTA');
new.SHH_SS = v('w') * v('h') * (1 - p('REPL')) / (1 - v('a')^(1 - p('SIGMA')) * new.XIU_SS * (1 - v('rho')) * (1 - v('s')));
end
