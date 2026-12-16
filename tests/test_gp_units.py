"""
Unit tests for the modules of the ``gp`` package.

Run with:  pytest tests/test_gp_units.py
"""

import inspect
import itertools
import math
import numbers
import pathlib
import random
import sys

import numpy as np
import pytest

# Test the working tree, not an installed copy of the package.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import gp.functions as F
from gp.functions import ADD, SUB, MUL, DIV
from gp.loss import (absolute_error, mean_absolute_error, mean_squared_error, root_mean_squared_error,
                     linear_scaling_mse, linear_scaling_coeff, euclidean_distance, absolute_distance,
                     hamming_distance, hamming_distance_bitwise)
from gp.problem import Problem, BlackBox, PolicySearch, ProgramSynthesis
from gp.tinyverse import (Function, Var, Const, GPConfig, GPHyperparameters, GPModel, GPState, Checkpointer)
from gp.tiny_cgp import TinyCGP, CGPConfig, CGPHyperparameters, CGPIndividual
from gp.tiny_tgp import TinyTGP, TGPHyperparameters, TGPIndividual, Node, node_size
from gp.tiny_lgp import TinyLGP, LGPConfig, LGPHyperparameters, LGPIndividual, Instruction, LGP_CONDITIONS
from gp.tiny_ge import TinyGE, GEHyperparameters, GEIndividual
from gp.types import f64, i64
from gp.util import get_model

X0, X1, C2 = Var(0), Var(1), Const(2.0)
GRAMMAR = {"<expr>": ["ADD(<expr>, <expr>)", "MUL(<expr>, <expr>)", "<v>"], "<v>": ["x0", "x1"]}
DATA = [[a, b] for a in (-2, -1, 0, 1, 2) for b in (-1, 0, 3)]
TARGET = [a + b for a, b in DATA]


# ----------------------------------------------------------------------------- fixtures & helpers

@pytest.fixture
def cfg(tmp_path):
    return dict(global_seed=42, num_jobs=1, max_generations=20, stopping_criteria=0.0, minimizing_fitness=True,
                ideal_fitness=0.0, silent_algorithm=True, silent_evolver=True, minimalistic_output=True,
                num_outputs=1, report_interval=1, max_time=60, checkpoint_dir=str(tmp_path), experiment_name="t")


@pytest.fixture
def problem():
    return BlackBox(DATA, TARGET, mean_squared_error, 1e-9, True)


def force_choices(monkeypatch, *indices):
    """Make the next ``random.choice`` calls return ``seq[i]`` for the given indices, then behave normally."""
    original, queue = random.choice, list(indices)
    monkeypatch.setattr(random, "choice", lambda seq: seq[queue.pop(0)] if queue else original(seq))


def cgp_parts(cfg, functions=(ADD, SUB, MUL, DIV), terminals=(X0, X1), **hp):
    config = CGPConfig(**cfg, num_inputs=len(terminals), num_functions=len(functions), max_arity=2)
    hp = CGPHyperparameters(**dict(mu=1, lmbda=4, num_function_nodes=10, levels_back=10,
                                   strict_selection=True, mutation_rate=0.1) | hp)
    return list(functions), list(terminals), config, hp


def tgp_parts(cfg, **hp):
    hp = TGPHyperparameters(**dict(pop_size=10, mutation_rate=0.3, cx_rate=0.7, tournament_size=3,
                                   max_size=20, max_depth=4, erc=False) | hp)
    return [ADD, SUB, MUL], [X0, X1], GPConfig(**cfg), hp


def lgp_parts(cfg, **hp):
    return [ADD, SUB, MUL, DIV], [X0, X1], LGPConfig(num_registers=4, **cfg), LGPHyperparameters(**hp)


def ge_hp(**hp):
    return GEHyperparameters(**dict(pop_size=10, mutation_rate=0.1, cx_rate=0.9, tournament_size=2,
                                    genome_length=20, codon_size=256, penalty_value=1e6) | hp)


def make_cgp(cfg, **kw): return TinyCGP(*cgp_parts(cfg, **kw))
def make_tgp(cfg, **kw): return TinyTGP(*tgp_parts(cfg, **kw))
def make_lgp(cfg, **kw): return TinyLGP(*lgp_parts(cfg, **kw))
def make_ge(cfg, **kw): return TinyGE([ADD, MUL], GRAMMAR, ["x0", "x1"], GPConfig(**cfg), ge_hp(**kw))


# ============================================================================= gp.functions

FUNCTIONS = {name: f for name, f in vars(F).items() if isinstance(f, Function)}
BITWISE = {"AND", "OR", "NOT", "NOTA", "NOTB", "NAND", "NOR", "XOR", "XNOR", "BUFA", "BUFB", "SHFTL", "SHFTR"}
REAL_VALUED = {n: f for n, f in FUNCTIONS.items() if n not in BITWISE}
FINITE_REALS = [0, 1, -1, 2, -3, 0.0, 0.5, -0.5, 1e-12, -1e-12, 3.7, -3.7, 1e6, -1e6]
NON_FINITE = [float("inf"), float("-inf"), float("nan"), 0.0, 1.0]
INTS = [0, 1, -1, 5, 2**31 - 1, -2**31]


def required_params(fn):
    if isinstance(fn, np.ufunc):
        return fn.nin
    params = inspect.signature(fn).parameters.values()
    return sum(p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_function_metadata_matches_callable(name):
    f = FUNCTIONS[name]
    assert f.name and f.arity == required_params(f.function)
    with pytest.raises(AssertionError):  # wrong number of arguments is rejected
        f(*([1] * (f.arity + 1)))


@pytest.mark.parametrize("x, expected", [(1, True), (0.1, True), (0, False), (-0.5, False), (float("nan"), False)])
def test_f2b(x, expected):
    assert F.f2b(x) is expected


def test_b2f():
    assert (F.b2f(True), F.b2f(False)) == (1.0, 0.0)


@pytest.mark.parametrize("x, expected", [(5, 5), (2.7, 2), (-2.7, -2), (np.int64(3), 3), (np.float32(4.9), 4),
                                         (True, 1), (float("nan"), 0)])
def test_p2i_converts_to_python_int(x, expected):
    result = F.p2i(x)
    assert result == expected and type(result) is int


@pytest.mark.parametrize("x, expected", [(float("inf"), 10), (float("-inf"), -10), (1e300, 10), (10**20, 10),
                                         (-(10**20), -10)])
def test_p2i_clips(x, expected):
    assert F.p2i(x, clip=10) == expected


@pytest.mark.parametrize("f, args, expected", [
    (ADD, (2, 3), 5), (SUB, (2, 3), -1), (F.SUB2F, (True, False), 1.0), (MUL, (2, 3), 6), (DIV, (3, 2), 1.5),
    (F.INV, (4,), 0.25), (F.ABS, (-2,), 2), (F.EXP, (1,), math.e), (F.LOG, (math.e,), 1), (F.LOG, (-math.e,), 1),
    (F.SQRT, (9,), 3), (F.SQRT, (-9,), 3), (F.SQR, (-3,), 9), (F.CUBE, (-2,), -8), (F.POW, (2, 3), 8),
    (F.SIN, (0,), 0), (F.COS, (0,), 1), (F.TAN, (0,), 0), (F.ARCSIN, (1,), math.pi / 2), (F.ARCCOS, (1,), 0),
    (F.ARCTAN, (1,), math.pi / 4), (F.ID, (7,), 7), (F.CEIL, (1.2,), 2), (F.FLOOR, (-1.2,), -2),
    (F.MOD, (7, 3), 1), (F.NEG, (2,), -2),
])
def test_arithmetic_values(f, args, expected):
    assert f(*args) == pytest.approx(expected)


@pytest.mark.parametrize("f, args, expected", [
    (DIV, (1, 0), 1e8), (DIV, (0, 0), 0), (DIV, (-1, 0), -1e8), (F.INV, (0,), 1e8), (F.LOG, (0,), 0),
    (F.EXP, (1000,), 50), (F.EXP, (-1000,), 0), (F.SQR, (1e200,), 1e100), (F.CUBE, (-1e200,), -1e100),
    (F.POW, (10.0, 400.0), 1e100), (F.POW, (0.0, -1.0), 1e100),
])
def test_protected_operators_return_safe_values(f, args, expected):
    assert f(*args) == pytest.approx(expected)


def test_pdiv_is_elementwise_on_arrays():
    np.testing.assert_allclose(F.pdiv(np.array([1.0, 4.0, 3.0]), np.array([0.0, 2.0, 1e-9])), [1e8, 2.0, 3 / 1.1e-8])


@pytest.mark.parametrize("y", [-1e-9, -1e-12])
def test_pdiv_keeps_sign_for_tiny_negative_denominators(y):
    assert F.pdiv(1.0, y) < 0


@pytest.mark.parametrize("f, args, expected", [(F.SQR, (10**10,), 1e20), (F.CUBE, (10**7,), 1e21),
                                               (F.POW, (10, 30), 1e30)])
def test_power_functions_do_not_silently_overflow_on_ints(f, args, expected):
    assert f(*args) == pytest.approx(expected)


BIT_INPUTS = [(0, 0), (0, 1), (1, 0), (1, 1)]


@pytest.mark.parametrize("name, table", [
    ("AND", [0, 0, 0, 1]), ("OR", [0, 1, 1, 1]), ("XOR", [0, 1, 1, 0]), ("NAND", [1, 1, 1, 0]),
    ("NOR", [1, 0, 0, 0]), ("XNOR", [1, 0, 0, 1]), ("NOTA", [1, 1, 0, 0]), ("NOTB", [1, 0, 1, 0]),
    ("BUFA", [0, 0, 1, 1]), ("BUFB", [0, 1, 0, 1]),
])
def test_bitwise_truth_tables(name, table):
    assert [FUNCTIONS[name](a, b) & 1 for a, b in BIT_INPUTS] == table


def test_bitwise_unary():
    assert [F.NOT(0) & 1, F.NOT(1) & 1, F.SHFTL(1), F.SHFTL(0), F.SHFTR(2), F.SHFTR(1)] == [1, 0, 2, 0, 1, 0]
    assert F.AND(0b1100, 0b1010) == 0b1000 and F.XOR(0b1100, 0b1010) == 0b0110  # works on full words


@pytest.mark.parametrize("name, table", [
    ("lAND", [0, 0, 0, 1]), ("lOR", [0, 1, 1, 1]), ("lXOR", [0, 1, 1, 0]), ("lNAND", [1, 1, 1, 0]),
    ("lNOR", [1, 0, 0, 0]),
])
@pytest.mark.parametrize("false, true", [(0.0, 1.0), (-1.5, 2.0)])  # values <= 0 count as False
def test_logical_truth_tables(name, table, false, true):
    as_float = {0: false, 1: true}
    assert [FUNCTIONS[name](as_float[a], as_float[b]) for a, b in BIT_INPUTS] == [float(t) for t in table]


def test_logical_not():
    assert (F.lNOT(0.0), F.lNOT(-3.0), F.lNOT(0.5)) == (1.0, 1.0, 0.0)


@pytest.mark.parametrize("f, args, expected", [
    (F.LT, (1, 2), 1.0), (F.LT, (2, 2), 0.0), (F.LTE, (2, 2), 1.0), (F.LTE, (3, 2), 0.0), (F.GT, (3, 2), 1.0),
    (F.GT, (2, 2), 0.0), (F.GTE, (2, 2), 1.0), (F.GTE, (1, 2), 0.0), (F.EQ, (2, 2), 1.0), (F.EQ, (2, 3), 0.0),
    (F.NEQ, (2, 3), 1.0), (F.NEQ, (2, 2), 0.0), (F.MIN, (2, -1), -1), (F.MAX, (2, -1), 2),
    (F.IF, (1, 5, 7), 5), (F.IF, (0, 5, 7), 7), (F.IF, (-1, 5, 7), 7), (F.IFLEZ, (0, 5, 7), 5),
    (F.IFLEZ, (1, 5, 7), 7), (F.IFGTZ, (0, 5, 7), 7), (F.IFGTZ, (0.1, 5, 7), 5),
])
def test_comparison_and_conditionals(f, args, expected):
    assert f(*args) == expected


# --- Closure: every function must accept any value of its domain and return a value of that domain.

def _real(x):
    return isinstance(x, numbers.Real) or isinstance(x, np.bool_)


@pytest.mark.parametrize("name", REAL_VALUED)
def test_closure_real_valued_functions_on_finite_inputs(name):
    f = REAL_VALUED[name]
    for args in itertools.product(FINITE_REALS, repeat=f.arity):
        with np.errstate(all="ignore"):
            try:
                result = f(*args)
            except Exception as e:
                pytest.fail(f"{name}{args} raised {e!r}")
        assert _real(result) and math.isfinite(result), f"{name}{args} -> {result!r}"


@pytest.mark.parametrize("name", REAL_VALUED)
def test_closure_real_valued_functions_accept_non_finite_inputs(name):
    f = REAL_VALUED[name]
    for args in itertools.product(NON_FINITE, repeat=f.arity):
        with np.errstate(all="ignore"):
            try:
                result = f(*args)
            except Exception as e:
                pytest.fail(f"{name}{args} raised {e!r}")
        assert _real(result), f"{name}{args} -> {result!r}"


@pytest.mark.parametrize("name", sorted(BITWISE))
def test_closure_bitwise_functions_on_integers(name):
    f = FUNCTIONS[name]
    for args in itertools.product(INTS, repeat=f.arity):
        assert isinstance(f(*args), int)


def test_closure_under_composition():
    """Outputs of any real-valued function are valid inputs for any other one (random nested programs)."""
    rng, funcs = random.Random(0), list(REAL_VALUED.items())

    def run(depth):
        if depth == 0 or rng.random() < 0.2:
            return rng.choice(FINITE_REALS)
        name, f = rng.choice(funcs)
        args = [run(depth - 1) for _ in range(f.arity)]
        try:
            return f(*args)
        except Exception as e:
            pytest.fail(f"{name}{tuple(args)} raised {e!r}")

    with np.errstate(all="ignore"):
        for _ in range(500):
            assert _real(run(5))


# ============================================================================= gp.loss

def test_basic_losses():
    x, y = [1, 2, 4], [2, 4, 4]
    assert absolute_error(x, y) == 3
    assert mean_absolute_error(x, y) == pytest.approx(1)
    assert mean_squared_error(x, y) == pytest.approx(5 / 3)
    assert root_mean_squared_error(x, y) == pytest.approx(math.sqrt(5 / 3))


@pytest.mark.parametrize("loss", [absolute_error, mean_absolute_error, mean_squared_error, root_mean_squared_error,
                                  euclidean_distance, absolute_distance, hamming_distance, hamming_distance_bitwise,
                                  linear_scaling_mse])
def test_losses_are_zero_for_identical_inputs(loss):
    assert loss([1, 2, 3, 5], np.array([1, 2, 3, 5])) == pytest.approx(0)


@pytest.mark.parametrize("loss", [absolute_error, mean_squared_error, euclidean_distance, hamming_distance])
def test_losses_are_symmetric(loss):
    assert loss([1, 5, 2], [3, 1, 2]) == pytest.approx(loss([3, 1, 2], [1, 5, 2]))


def test_distances():
    assert euclidean_distance([0, 0], [3, 4]) == 5
    assert absolute_distance([1, -1], [0, 1]) == 3
    assert hamming_distance([1, 0, 1], [1, 1, 0]) == 2
    assert hamming_distance_bitwise([0b1011, 0], [0b0001, 0b11]) == 4
    assert hamming_distance_bitwise([0b1_0000_0000], [0], bin_length=8) == 0  # bits beyond bin_length ignored
    assert hamming_distance_bitwise([-1], [0], bin_length=8) == 8


@pytest.mark.parametrize("dist", [euclidean_distance, absolute_distance, hamming_distance, hamming_distance_bitwise])
def test_distances_reject_mismatched_dimensions(dist):
    with pytest.raises(ValueError):
        dist([1, 2, 3], [1, 2])


@pytest.mark.parametrize("x", [[1.0, 2.0, 3.0, 4.0], np.array([1.0, 2.0, 3.0, 4.0]), [1.0, 2.0]])
def test_linear_scaling_recovers_affine_relation(x):
    y = 3 * np.asarray(x) + 2
    assert linear_scaling_mse(x, y) == pytest.approx(0, abs=1e-12)
    assert np.allclose(linear_scaling_coeff(x, y), (3, 2))


@pytest.mark.parametrize("x", [[2.0, 2.0, 2.0], [1.0, np.nan, 3.0], [1.0, np.inf, 3.0]])
def test_linear_scaling_degenerate_inputs_fall_back_to_variance(x):
    y = np.array([1.0, 2.0, 6.0])
    assert linear_scaling_mse(x, y) == pytest.approx(np.var(y))
    assert linear_scaling_coeff(x, y) == (0, pytest.approx(3.0))


# ============================================================================= gp.types / gp.util

def test_type_aliases():
    assert f64 is np.float64 and i64 is np.int64


@pytest.mark.parametrize("rep, parts, cls", [("CGP", cgp_parts, TinyCGP), ("TGP", tgp_parts, TinyTGP),
                                             ("LGP", lgp_parts, TinyLGP)])
def test_get_model_dispatches_to_representation(cfg, rep, parts, cls):
    functions, terminals, config, hp = parts(cfg)
    assert isinstance(get_model(rep, functions, terminals, hp, config), cls)
    with pytest.raises(ValueError):
        get_model("XYZ", functions, terminals, hp, config)


def test_get_model_ge(cfg):
    assert isinstance(get_model("GE", [ADD, MUL], ["x0", "x1"], ge_hp(), GPConfig(**cfg), GRAMMAR), TinyGE)


# ============================================================================= gp.tinyverse

def test_function_var_const():
    f = Function(2, "F", lambda a, b: a - b)
    assert f(5, 3) == 2 and f.custom is None
    assert (Var(3)(), Var(3).arity, Var(3).const, Var(3).name, Var(1, "x").name) == (3, 0, False, "Var", "x")
    assert (C2(), C2.arity, C2.const, C2.name) == (2.0, 0, True, "Const")


def test_gp_individual_state():
    assert CGPIndividual([1, 2]).evaluated is False
    ind = CGPIndividual([1, 2], 0.5)
    assert ind.list() == [[1, 2], 0.5]
    assert ind.evaluated is True


def test_config_and_hyperparameter_dict_roundtrip(cfg, tmp_path, monkeypatch):
    config = GPConfig.from_dict(cfg | {"unknown": 1})
    assert config.as_dict()["global_seed"] == 42 and not hasattr(config, "unknown")
    hp = GPHyperparameters.from_dict(dict(pop_size=5, mutation_rate=0.1, cx_rate=0.5, tournament_size=2, junk=0))
    assert hp.pop_size == 5 and hp.discard_invalid is True and hp.space["pop_size"] == (10, 5000)
    monkeypatch.chdir(tmp_path)
    hp.to_yaml()
    assert "tournament_size" in (tmp_path / "hp.yml").read_text()


def test_checkpointer_works_with_default_config(cfg, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    defaults = {k: v for k, v in cfg.items() if k not in ("checkpoint_dir", "experiment_name")}
    assert pathlib.Path(Checkpointer(GPConfig(**defaults), None).path).is_dir()


def test_checkpoint_write_and_load_roundtrip(cfg):
    model = make_cgp(cfg)
    for i, ind in enumerate(model.population):
        ind.fitness = float(i)
    model.generation_number, model.num_evaluations = 7, 99
    model.checkpointer.write(model.state())
    ckpt = model.checkpointer.load(pathlib.Path(model.checkpointer.path) / "checkpoint_gen_7.dill")
    assert (ckpt["generation"], ckpt["evaluations"]) == (7, 99)
    assert ckpt["population"] == [[ind.genome, ind.fitness] for ind in model.population]
    assert isinstance(model.state(), GPState)


def test_resume_continues_from_checkpoint(cfg, problem):
    model = make_cgp(cfg | {"max_generations": 3})
    ckpt = {"generation": 3, "evaluations": 1000, "population": [[ind.genome, None] for ind in model.population]}
    model.resume(ckpt, problem)
    assert model.num_evaluations >= 1000


class Dummy(GPModel):
    """Minimal concrete GPModel: the fitness of an individual is its single gene."""
    valid, complexity = True, 3.0

    def init_population(self): self.population = [CGPIndividual([v]) for v in (3, 1, 2)]
    def is_valid(self, genome): return self.valid
    def eval_complexity(self, genome): return self.complexity
    def evaluate_individual(self, genome, problem): return float(genome[0])
    pipeline = selection = predict = expression = lambda self, *args: None


def make_dummy(cfg, minimizing=True, valid=True, constraints=lambda g: 0.0, **hp):
    hp = GPHyperparameters(**dict(pop_size=3, mutation_rate=0, cx_rate=0, tournament_size=2) | hp)
    model = Dummy(GPConfig(**cfg | {"minimizing_fitness": minimizing, "constraints": constraints}), hp)
    model.valid = valid
    model.init_population()
    return model


@pytest.mark.parametrize("minimizing, expected", [(True, 11.5), (False, 8.5)])
def test_penalize_complexity(cfg, minimizing, expected):
    model = make_dummy(cfg, minimizing, penalization_complexity_factor=0.5)
    assert model.penalize(10.0, [10]) == expected


@pytest.mark.parametrize("minimizing, expected", [(True, math.inf), (False, -math.inf)])
def test_penalize_discards_invalid_and_infeasible(cfg, minimizing, expected):
    assert make_dummy(cfg, minimizing, valid=False).penalize(1.0, [1]) == expected
    model = make_dummy(cfg, minimizing, constraints=lambda g: 2.0, discard_infeasible=True)
    assert model.penalize(1.0, [1]) == expected


def test_penalize_weights_violations_and_invalidity(cfg):
    model = make_dummy(cfg, valid=False, constraints=lambda g: 2.0, discard_invalid=False,
                       penalization_feasibility_factor=0.5, penalization_validity_factor=4.0)
    assert model.penalize(1.0, [1]) == 1.0 + 0.5 * 2.0 + 4.0


@pytest.mark.parametrize("minimizing, best", [(True, 1.0), (False, 3.0)])
def test_evaluate_returns_best_and_counts(cfg, minimizing, best):
    model = make_dummy(cfg, minimizing)
    found = model.evaluate(Problem(1, "p", minimizing=minimizing))
    assert found.fitness == best and model.best_individual.fitness == best and model.num_evaluations == 3
    assert [ind.fitness for ind in model.population] == [3.0, 1.0, 2.0]


def test_evaluate_does_not_reevaluate_known_fitness(cfg):
    model = make_dummy(cfg)
    model.population[0].fitness = -5.0  # gene says 3, cached fitness wins
    assert model.evaluate(Problem(1, "p")).fitness == -5.0


def test_reports(cfg, capsys):
    model = make_dummy(cfg)
    model.report_generation(False, 4, 0.5, 2)
    model.report_generation(False, 5, 0.5, 2)  # not on the interval
    model.report_job(1, 10, 0.5, False, False)
    model.report_job(1, 10, 0.5, False, True)
    model.report_job(1, 10, 0.5, True, False)  # silent
    assert capsys.readouterr().out.splitlines() == [
        "Generation #4 - Best Fitness: 0.5", "Job #1 - Evaluations: 10 - Best Fitness: 0.5", "10;0.5"]


# ============================================================================= gp.problem

class Echo:
    """Stub model that predicts its observation."""
    def predict(self, genome, observation): return list(observation)


@pytest.mark.parametrize("minimizing, better, ideal", [(True, (1, 2), 0.0), (False, (2, 1), 1.0)])
def test_problem_comparisons(minimizing, better, ideal):
    p = Problem(1, "p", minimizing=minimizing)
    p.ideal = 0.5
    assert p.is_better(*better) and not p.is_better(*better[::-1]) and not p.is_better(1, 1)
    assert p.is_ideal(ideal) and p.is_ideal(0.5) and not p.is_stop()


def test_blackbox_unidimensional_and_counting():
    p = BlackBox([[1], [2], [3]], [1, 2, 5], absolute_distance, 0.0, True)
    assert p.evaluate(None, Echo()) == 2 and p.num_evaluations == 1
    p.reset()
    assert p.num_evaluations == 0


def test_blackbox_multidimensional_sums_loss_per_output():
    p = BlackBox([[1, 10], [2, 20]], [[1, 11], [0, 20]], absolute_distance, 0.0, True)
    assert not p.unidim and p.evaluate(None, Echo()) == 1 + 2


def test_program_synthesis():
    p = ProgramSynthesis([(5, 1), (-5, 0), (0, 0), (3, 0)])  # (input, label); models read observation[0]
    assert p.evaluate(None, Echo()) == 3 and not p.is_ideal(3) and p.is_ideal(4)
    assert (p.sigmoid(1e6), p.sigmoid(-1e6), p.sigmoid(0)) == (1.0, pytest.approx(0.0), 0.5)
    assert (p.binary_step(0), p.binary_step(1e-3), p.binary_step(-1e6)) == (0, 1, 0)


def test_policy_search_counts_steps_and_stops():
    gym = pytest.importorskip("gymnasium")
    p = PolicySearch(gym.make("CartPole-v1"), 500, False, num_episodes_=1, max_steps_=5)

    class Left:
        def predict(self, genome, obs): return [1.0, 0.0]

    reward = p.evaluate(None, Left())
    assert reward >= 1 and p.step_cnt == reward and p.is_stop() and p.num_evaluations == 1


# ============================================================================= Shared representation checks

MODELS = {"CGP": make_cgp, "TGP": make_tgp, "LGP": make_lgp, "GE": make_ge}


@pytest.mark.parametrize("rep", MODELS)
def test_evolve_keeps_fitness_consistent_with_genomes(cfg, problem, rep):
    """After evolution every stored fitness must still belong to the genome it is stored with
    (catches offspring that alias and later modify their parents' genomes)."""
    model = MODELS[rep](cfg | {"max_generations": 30})
    best = model.evolve(problem)

    def reevaluate(ind):
        return model.penalize(model.evaluate_individual(ind.genome, problem), ind.genome)

    assert best.fitness == pytest.approx(reevaluate(best), nan_ok=True)
    evaluated = [ind for ind in model.population if ind.fitness is not None]
    assert best.fitness <= min(ind.fitness for ind in evaluated)
    for ind in evaluated:
        assert ind.fitness == pytest.approx(reevaluate(ind), nan_ok=True)


# ============================================================================= gp.tiny_cgp

CGP_GENOME = [0, 0, 1,  2, 2, 0,  1, 0, 0,  3]  # n2=ADD(x0,x1), n3=MUL(n2,x0), n4=SUB(x0,x0) (inactive), out=n3


@pytest.fixture
def cgp3(cfg):
    return make_cgp(cfg, num_function_nodes=3, levels_back=3)


def assert_valid_cgp_genome(m, genome):
    assert len(genome) == m.config.num_genes
    for pos, gene in enumerate(genome):
        assert 0 <= gene <= m.max_gene(pos)
        if m.phenotype(pos) == m.GeneType.CONNECTION:
            assert gene >= m.node_number(pos) - m.hyperparameters.levels_back


def test_cgp_layout(cfg):
    m = make_cgp(cfg | {"num_outputs": 2})
    assert m.config.genes_per_node == 3 and m.config.num_genes == 10 * 3 + 2
    assert len(m.population) == m.hyperparameters.population_size == 5
    types = [m.phenotype(p) for p in range(m.config.num_genes)]
    assert types[:3] == [m.GeneType.FUNCTION, m.GeneType.CONNECTION, m.GeneType.CONNECTION]
    assert types[-2:] == [m.GeneType.OUTPUT] * 2 and types.count(m.GeneType.FUNCTION) == 10
    for node in range(2, 12):
        assert m.node_number(m.node_position(node)) == node


def test_cgp_max_gene_bounds_are_tight(cfg):
    m = make_cgp(cfg, num_function_nodes=5, levels_back=5)
    observed = np.max([m.init_genome() for _ in range(3000)], axis=0)
    assert list(observed) == [m.max_gene(p) for p in range(m.config.num_genes)]
    assert m.max_gene(0) == 3 and m.max_gene(1) == 1 and m.max_gene(m.config.num_genes - 1) == 2 + 5 - 1


@pytest.mark.parametrize("levels_back", [1, 2, 10])
def test_cgp_init_and_mutation_respect_ranges_and_levels_back(cfg, levels_back):
    m = make_cgp(cfg, levels_back=levels_back, mutation_rate=1.0)
    for ind in m.population:
        assert_valid_cgp_genome(m, ind.genome)
        m.mutation(ind.genome)
        assert_valid_cgp_genome(m, ind.genome)


def test_cgp_decoding_and_expression(cgp3):
    assert cgp3.active_nodes(CGP_GENOME) == [2, 3] and cgp3.active_nodes(CGP_GENOME, reverse=True) == [3, 2]
    assert cgp3.eval_complexity(CGP_GENOME) == 2
    assert cgp3.decode(CGP_GENOME) == cgp3.decode_optimized(CGP_GENOME) == [[0, 1, 2, 3]]
    assert cgp3.expression(CGP_GENOME) == ["MUL(ADD(Var(0), Var(1)), Var(0))"]
    assert cgp3.predict(CGP_GENOME, [2, 3]) == cgp3.predict_iter(CGP_GENOME, [2, 3]) == [10]
    assert cgp3.node_function(3, CGP_GENOME) == 2 and cgp3.node_connections(3, CGP_GENOME) == [2, 0]
    assert cgp3.evaluate_node(2, CGP_GENOME, [2, 3, 99]) == 5  # surplus args are cut to arity
    assert cgp3.is_valid(CGP_GENOME)


def test_cgp_evaluate_observation(cgp3):
    assert cgp3.evaluate_observation(CGP_GENOME, [2, 3]) == [10]


@pytest.mark.parametrize("output, expr, value", [(1, "Var(1)", 3), (4, "SUB(Var(0), Var(0))", 0)])
def test_cgp_output_to_input_or_inactive_node(cgp3, output, expr, value):
    genome = CGP_GENOME[:-1] + [output]
    assert cgp3.expression(genome) == [expr] and cgp3.predict(genome, [2, 3]) == [value]
    assert cgp3.active_nodes(genome) == ([] if output < 2 else [4])


def test_cgp_constant_terminals(cfg):
    m = make_cgp(cfg, terminals=(X0, C2), num_function_nodes=3, levels_back=3)
    assert m.input_type(1) == m.TerminalType.CONSTANT and m.input_type(0) == m.TerminalType.VARIABLE
    assert m.expression(CGP_GENOME) == ["MUL(ADD(Var(0), Const(2.0)), Var(0))"]
    assert m.predict(CGP_GENOME, [3, 999]) == m.predict_iter(CGP_GENOME, [3, 999]) == [15]


def test_cgp_decoders_and_predictors_agree_on_random_genomes(cfg):
    m = make_cgp(cfg | {"num_outputs": 3}, terminals=(X0, X1, C2), num_function_nodes=15, levels_back=5)
    for _ in range(200):
        g = m.init_genome()
        assert m.decode(g) == m.decode_optimized(g)
        assert m.predict(g, [1.5, -2.0, 0]) == pytest.approx(m.predict_iter(g, [1.5, -2.0, 0]))
        assert len(m.expression(g)) == 3


def test_cgp_mutation_changes_a_bounded_number_of_genes_in_place(cfg):
    m = make_cgp(cfg, mutation_rate=0.3)
    genome = m.init_genome()
    old = genome.copy()
    m.mutation(genome)
    assert 0 < sum(a != b for a, b in zip(old, genome)) <= int(0.3 * m.config.num_genes)


def test_cgp_mutation_rate_edge_cases(cfg):
    m = make_cgp(cfg, mutation_rate=0.0)
    genome = m.init_genome()
    old = genome.copy()
    m.mutation(genome)
    assert genome == old
    m.hyperparameters.mutation_rate = None
    with pytest.raises(ValueError):
        m.mutation(genome)


def test_cgp_breed_creates_independent_offspring(cfg):
    m = make_cgp(cfg, mutation_rate=0.3)
    parent = CGPIndividual(m.init_genome(), 1.0)
    snapshot = parent.genome.copy()
    m.breed(parent)
    assert len(m.population) == 5 and m.population[0] is parent and parent.genome == snapshot
    for child in m.population[1:]:
        assert child.genome is not parent.genome and child.fitness is None
        assert_valid_cgp_genome(m, child.genome)
    assert any(child.genome != snapshot for child in m.population[1:])


@pytest.mark.parametrize("minimizing, fitnesses, best", [(True, [3, 0, 2, 0, 5], 0), (False, [3, 5, 2, 5, 0], 5)])
def test_cgp_selection(cfg, minimizing, fitnesses, best):
    m = make_cgp(cfg | {"minimizing_fitness": minimizing})
    m.population = [CGPIndividual([i], f) for i, f in enumerate(fitnesses)]
    assert m.selection() is m.population[1]  # strict: first of the best
    m.hyperparameters.strict_selection = False  # neutral drift: any of the tied best
    picks = {id(m.selection()) for _ in range(50)}
    assert picks == {id(m.population[1]), id(m.population[3])}


def test_cgp_pipeline_keeps_population_size(cfg, problem):
    m = make_cgp(cfg)
    m.evaluate(problem)
    parent = m.best_individual
    best = m.pipeline(problem)
    assert len(m.population) == 5 and m.population[0] is parent and best.fitness <= parent.fitness


def test_cgp_individual_serialization():
    ind = CGPIndividual([1, 2], 0.5)
    assert str(ind) == "[1, 2];0.5" and ind.serialize_genome() == [1, 2]
    ind.deserialize_genome([3])
    assert ind.genome == [3]


# ============================================================================= gp.tiny_tgp

def leaf(t): return Node(t, [])
def tree1(): return Node(ADD, [leaf(X0), Node(MUL, [leaf(X1), leaf(C2)])])  # x0 + x1 * 2, 5 nodes
def tree2(): return Node(SUB, [leaf(X1), leaf(X0)])  # 3 nodes


MARK = leaf(Var(name_="MARK"))


def show(n):
    return f"{n.function.name}({', '.join(map(show, n.children))})" if n.children else f"{n.function.name}({n.function()})"


def preorder(n): return [n] + [m for c in n.children for m in preorder(c)]
def depth(n): return 1 + max(map(depth, n.children)) if n.children else 0  # in edges


def replace_at(n, i, sub):
    """Reference implementation: replace the i-th node (pre-order) of ``n`` by ``sub``."""
    if i == 0:
        return sub
    i, children = i - 1, []
    for c in n.children:
        children.append(replace_at(c, i, sub) if 0 <= i < node_size(c) else c)
        i -= node_size(c)
    return Node(n.function, children)


@pytest.fixture
def tgp(cfg):
    return make_tgp(cfg)


def test_tgp_tree_basics(tgp):
    t = tree1()
    assert node_size(t) == 5 and node_size(leaf(X0)) == 1 and depth(t) == 2
    assert tgp.expression([t]) == ["ADD(Var(0), MUL(Var(1), Const(2.0)))"]
    assert tgp.predict([t, tree2()], [3, 4]) == [11.0, 1]
    assert tgp.eval_complexity([t, tree2()]) == 8
    assert tgp.is_valid([t]) and not tgp.is_valid([t, t])


def test_tgp_initial_population(cfg):
    m = make_tgp(cfg | {"num_outputs": 2}, pop_size=11)
    assert len(m.population) == 11
    for ind in m.population:
        assert isinstance(ind, TGPIndividual) and ind.fitness is None and len(ind.genome) == 2
        assert all(depth(t) <= 4 and node_size(t) <= 20 for t in ind.genome)


def test_tgp_full_and_grow(tgp):
    full = tgp.tree_random_full(3, 1000)
    leaves = [n for n in preorder(full) if not n.children]
    assert all(depth(c) == 2 for c in full.children) and all(n.function in (X0, X1) for n in leaves)
    for _ in range(100):
        assert 2 <= depth(tgp.tree_random_grow(2, 4, 1000)) <= 3


def test_tgp_tree_generators_respect_max_size(tgp):
    too_big = {(gen.__name__, size, node_size(tree)) for size in range(1, 16) for _ in range(30)
               for gen, tree in ((tgp.tree_random_full, tgp.tree_random_full(5, size)),
                                 (tgp.tree_random_grow, tgp.tree_random_grow(1, 5, size)))
               if node_size(tree) > size}
    assert not too_big, f"(generator, max_size, actual size): {sorted(too_big)}"


def test_tgp_erc_constants(cfg):
    m = make_tgp(cfg, erc=True)
    consts = [n.function() for _ in range(20) for n in preorder(m.tree_random_full(3, 100)) if not n.children
              and n.function.const]
    assert consts and all(-100 <= c <= 100 for c in consts)


def test_tgp_subtree_crossover_replaces_exactly_the_chosen_subtree(tgp, monkeypatch):
    """For every crossover point i in parent 1 and donor point j in parent 2."""
    wrong = []
    for i, j in itertools.product(range(5), range(3)):
        p1, p2 = tree1(), tree2()
        force_choices(monkeypatch, j, i)  # pick donor node j, then insertion point i
        child = tgp.subtree_crossover(p1, p2)
        expected = show(replace_at(tree1(), i, preorder(tree2())[j]))
        if show(child) != expected:
            wrong.append(f"i={i}, j={j}: got {show(child)}, expected {expected}")
        assert (show(p1), show(p2)) == (show(tree1()), show(tree2()))  # parents untouched
    assert not wrong, "\n".join(wrong)


def test_tgp_crossover_on_multi_tree_changes_one_tree_only(cfg):
    m = make_tgp(cfg | {"num_outputs": 3})
    for _ in range(30):
        p1, p2 = [tree1(), tree1(), tree1()], [tree2(), tree2(), tree2()]
        child = m.crossover(p1, p2)
        assert len(child) == 3 and child is not p1
        assert sum(show(c) != show(tree1()) for c in child) <= 1
        assert [show(t) for t in p1] == [show(tree1())] * 3


@pytest.mark.parametrize("i", range(5))
def test_tgp_subtree_mutation_only_replaces_the_chosen_subtree(tgp, monkeypatch, i):
    parent = tree1()
    force_choices(monkeypatch, i)
    child = tgp.subtree_mutation(parent, 4, 20)
    assert show(replace_at(child, i, MARK)) == show(replace_at(tree1(), i, MARK))
    assert show(parent) == show(tree1()) and depth(child) <= 4


def test_tgp_mutation_returns_new_genome_and_respects_depth(cfg):
    m = make_tgp(cfg | {"num_outputs": 2})
    for _ in range(50):
        parent = [tree1(), tree2()]
        child = m.mutation(parent, 4, 20)
        assert child is not parent and len(child) == 2 and all(depth(t) <= 4 for t in child)
        assert [show(t) for t in parent] == [show(tree1()), show(tree2())]
        assert show(child[0]) == show(tree1()) or show(child[1]) == show(tree2())  # only one tree touched


def test_tgp_offspring_never_modify_parents(tgp):
    p1, p2 = [tree1()], [tree2()]
    for _ in range(50):
        tgp.mutation(tgp.crossover(p1, p2), 4, 20)
    assert (show(p1[0]), show(p2[0])) == (show(tree1()), show(tree2()))


@pytest.mark.parametrize("cx, mut, changed", [(0.0, 0.0, False), (1.0, 1.0, True)])
def test_tgp_perturb(cfg, cx, mut, changed):
    m = make_tgp(cfg, cx_rate=cx, mutation_rate=mut)
    offspring = [m.perturb([tree1()], [tree2()]) for _ in range(20)]
    assert all(isinstance(o, TGPIndividual) and o.fitness is None for o in offspring)
    assert any(show(o.genome[0]) != show(tree1()) for o in offspring) == changed


@pytest.mark.parametrize("minimizing, best", [(True, 0), (False, 9)])
def test_tgp_tournament_selection(cfg, minimizing, best):
    m = make_tgp(cfg | {"minimizing_fitness": minimizing}, tournament_size=200)
    m.population = [TGPIndividual([leaf(Const(f))], f) for f in range(10)]
    assert m.selection()[0].function() == best


def test_tgp_breed_keeps_size_and_elite(tgp, problem):
    tgp.evaluate(problem)
    elite = tgp.best_individual
    tgp.breed()
    assert len(tgp.population) == 10 and tgp.population[-1].genome is elite.genome
    assert tgp.population[-1].fitness == elite.fitness and all(i.fitness is None for i in tgp.population[:-1])


# ============================================================================= gp.tiny_lgp

def assert_valid_lgp_genome(m, genome):
    registers = {f"R{i}" for i in range(m.config.num_registers)}
    inputs = {f"I{i}" for i in range(len(m.terminals))}
    for dest, op, operands in genome:
        assert (dest is None and op in LGP_CONDITIONS) or (dest in registers and op in m.functions)
        assert len(operands) == op.arity
        assert all(o in registers | inputs or isinstance(o, float) for o in operands)
        assert sum(o not in registers for o in operands) <= (1 if op.arity > 1 else 0)


def lgp_snapshot(genome):
    return [(d, op.name, list(ops)) for d, op, ops in genome]


def test_lgp_config_registers(cfg):
    config = LGPConfig(num_registers=4, **cfg)
    m1 = TinyLGP([ADD], [X0], config, LGPHyperparameters(register_slack=2))
    assert m1.config.num_registers == 6
    m2 = TinyLGP([ADD], [X0], config, LGPHyperparameters(register_slack=2))
    assert m2.config.num_registers == 6  # building a second model must not grow the register file again


@pytest.mark.parametrize("branch, erc", [(0.0, False), (0.0, True), (0.5, True), (1.0, False)])
def test_lgp_random_genome_structure(cfg, branch, erc):
    m = make_lgp(cfg, branch_probability=branch, erc=erc, min_len=3, initial_max_len=7)
    genomes = [ind.genome for ind in m.population]
    assert len(genomes) == 10 and all(3 <= len(g) <= 7 for g in genomes)
    for g in genomes:
        assert_valid_lgp_genome(m, g)
    if branch == 1.0:
        assert all(i.dest is None for g in genomes for i in g)
    if erc:
        assert any(isinstance(o, float) and -1 <= o <= 1 for g in genomes for i in g for o in i.operands)


def test_lgp_predict(cfg):
    m = make_lgp(cfg)
    gt = Function(2, "GT", lambda a, b: a > b)
    prog = [Instruction("R0", ADD, ["I0", "I1"]), Instruction(None, gt, ["I0", "I1"]),
            Instruction("R0", MUL, ["R0", "R0"])]
    assert m.predict(prog[::2], [2, 3]) == [25]  # (x0 + x1)^2
    assert m.predict(prog, [2, 3]) == [5]  # 2 > 3 is false -> skip squaring
    assert m.predict(prog, [3, 2]) == [25]
    assert m.predict([Instruction("R0", ADD, ["R1", 0.5])], [0, 0]) == [0.5]  # constants & default registers
    assert m.predict([], [1, 1]) == [m.hyperparameters.default_value]


def test_lgp_predict_protection(cfg):
    m = make_lgp(cfg)
    div = Function(2, "DIV", lambda a, b: a / b)
    power = Function(2, "POW", lambda a, b: a ** b)
    assert m.predict([Instruction("R0", div, ["I0", "R1"])], [1, 1]) == [1e10]  # ZeroDivisionError
    assert m.predict([Instruction("R0", power, ["I0", 0.5])], [-1, 1]) == [1e10]  # complex result


def test_lgp_constant_terminal(cfg):
    m = TinyLGP([ADD], [X0, C2], LGPConfig(num_registers=2, **cfg), LGPHyperparameters())
    assert m.predict([Instruction("R0", ADD, ["I0", "I1"])], [3]) == [5.0]
    assert m.is_valid([Instruction("R0", ADD, ["I0", "R1"])])  # constants need not be used


def test_lgp_expression_complexity_validity(cfg):
    m = make_lgp(cfg)
    prog = [Instruction("R0", ADD, ["I0", "R1"]), Instruction("R1", MUL, ["R0", "I1"])]
    assert m.expression(prog) == "R0 = ADD(I0, R1)\nR1 = MUL(R0, I1)"
    assert m.eval_complexity(prog) == 6
    assert m.is_valid(prog) and not m.is_valid(prog[:1])


def test_lgp_individual_and_selection(cfg):
    ind = LGPIndividual([Instruction("R0", ADD, ["I0", "I1"])], 1.5)
    assert "l=1,f=1.5" in str(ind) and ind.serialize_genome() is ind.genome
    m = make_lgp(cfg, tournament_size=50)
    for i, individual in enumerate(m.population):
        individual.fitness = float(i)
    win, lose = m.tournament_selection(True)
    assert m.population[win].fitness <= m.population[lose].fitness
    with pytest.raises(NotImplementedError):
        m.selection()


def test_lgp_one_cut_crossover(cfg):
    m = make_lgp(cfg, insertion_rate=0.0, min_len=1, max_len=100)
    p1, p2 = LGPIndividual(m._create_random_genome(6, 6)), LGPIndividual(m._create_random_genome(6, 6))
    s1, s2 = lgp_snapshot(p1.genome), lgp_snapshot(p2.genome)
    for _ in range(30):
        child = m.crossover(p1, p2)
        assert isinstance(child, LGPIndividual) and child.fitness is None and child.genome is not p1.genome
        assert any(child.genome == p1.genome[:a] + p2.genome[b:] for a in range(6) for b in range(6))
    assert (lgp_snapshot(p1.genome), lgp_snapshot(p2.genome)) == (s1, s2)


def test_lgp_insertion_crossover_inserts_a_segment(cfg):
    m = make_lgp(cfg, insertion_rate=1.0, min_len=1, max_len=100, max_segment=4)
    p1, p2 = LGPIndividual(m._create_random_genome(8, 8)), LGPIndividual(m._create_random_genome(8, 8))
    for _ in range(30):
        assert 8 < len(m.crossover(p1, p2).genome) <= 8 + 4


@pytest.mark.parametrize("macro, min_len, max_len", [(0.0, 1, 100), (1.0, 6, 6)])
def test_lgp_crossover_falls_back_to_copy_of_parent(cfg, macro, min_len, max_len):
    m = make_lgp(cfg, macro_variation_rate=macro, min_len=min_len, max_len=max_len)
    p1, p2 = LGPIndividual(m._create_random_genome(6, 6)), LGPIndividual(m._create_random_genome(3, 3))
    for _ in range(20):
        child = m.crossover(p1, p2)
        assert min_len <= len(child.genome) <= max_len
        if macro == 0.0:
            assert child.genome == p1.genome and child.genome is not p1.genome


@pytest.mark.parametrize("op", [1, 2, 3, 4, 5])
def test_lgp_mutation_operators(cfg, monkeypatch, op):
    m = make_lgp(cfg, min_len=2, max_len=20, erc=True)
    ind = LGPIndividual(m._create_random_genome(6, 6))
    before = lgp_snapshot(ind.genome)
    force_choices(monkeypatch, op - 1)
    out = m.mutate(ind)
    assert isinstance(out, LGPIndividual) and out.fitness is None
    assert lgp_snapshot(ind.genome) == lgp_snapshot(out.genome)  # breed() ignores the return value
    after = lgp_snapshot(out.genome)
    assert_valid_lgp_genome(m, out.genome)
    if op == 4:
        assert len(after) == 7
    elif op == 5:
        assert 6 - m.hyperparameters.max_segment <= len(after) < 6
    else:
        diffs = [(b, a) for b, a in zip(before, after) if b != a]
        assert len(after) == 6 and len(diffs) <= 1
        for (d0, _, ops0), (d1, _, ops1) in diffs:
            kind = lambda o: o[0] if isinstance(o, str) else "const"
            assert [kind(o) for o in ops0] == [kind(o) for o in ops1]  # operand kinds preserved


def test_lgp_deletion_at_minimum_length_is_a_noop(cfg, monkeypatch):
    m = make_lgp(cfg, min_len=3)
    ind = LGPIndividual(m._create_random_genome(3, 3))
    before = lgp_snapshot(ind.genome)
    force_choices(monkeypatch, 4)
    out = m.mutate(ind)
    assert isinstance(out, LGPIndividual) and lgp_snapshot(out.genome) == before


@pytest.mark.parametrize("op", [1, 2, 3])
def test_lgp_mutation_keeps_branches_as_branches(cfg, monkeypatch, op):
    m = make_lgp(cfg, branch_probability=1.0)
    ind = LGPIndividual(m._create_random_genome(5, 5))
    force_choices(monkeypatch, op - 1)
    m.mutate(ind)
    assert_valid_lgp_genome(m, ind.genome)


def test_lgp_mutating_offspring_leaves_parents_untouched(cfg):
    m = make_lgp(cfg, macro_variation_rate=0.0)
    parent = LGPIndividual(m._create_random_genome(6, 6))
    before = lgp_snapshot(parent.genome)
    for _ in range(50):
        m.mutate(m.crossover(parent, parent))
    assert lgp_snapshot(parent.genome) == before


def test_lgp_evaluate_individual_evaluates_once(cfg, problem):
    m = make_lgp(cfg)
    m.evaluate_individual(m.population[0].genome, problem)
    assert problem.num_evaluations == 1


def test_lgp_breed_keeps_population_sorted(cfg, problem):
    m = make_lgp(cfg)
    m.evaluate(problem)
    best = m.breed(problem)
    fitness = [i.fitness for i in m.population]
    assert len(m.population) == 10 and fitness == sorted(fitness) and best is m.population[0]


# ============================================================================= gp.tiny_ge

@pytest.fixture
def ge(cfg):
    return make_ge(cfg)


@pytest.mark.parametrize("genome, expr, complexity", [
    ([0, 2, 0, 2, 1], "ADD(x0, x1)", 5),
    ([3, 5, 2, 2, 7, 4, 4], "ADD(x0, x1)", 5),  # codons are taken modulo the number of choices
    ([2, 1, 99, 99], "x1", 2),  # surplus codons are ignored
    ([0, 2], "ADD(<v>, <expr>)", 2),  # genome exhausted -> incomplete mapping
    ([], "<expr>", 0),
])
def test_ge_mapping(ge, genome, expr, complexity):
    assert ge.expression(genome) == expr and ge.eval_complexity(genome) == complexity
    assert ge.is_valid(genome) == ("<" not in expr)


def test_ge_init_population(ge):
    assert len(ge.population) == 10
    assert all(len(i.genome) == 20 and all(0 <= c <= 256 for c in i.genome) for i in ge.population)


def test_ge_predict_and_penalty(ge, problem):
    assert ge.predict([0, 2, 0, 2, 1], [2, 3]) == [5]
    assert ge.predict([1, 2, 0, 2, 0], [3, 1]) == [9]
    assert ge.evaluate_individual([0, 2], problem) == 1e6
    assert ge.evaluate_individual([0, 2, 0, 2, 1], problem) == 0


def test_ge_crossover_is_one_point(ge):
    p1, p2 = list(range(10)), list(range(100, 110))
    for _ in range(50):
        child = ge.crossover(p1, p2)
        assert len(child) == 10 and child not in (p1, p2)
        assert any(child in (p1[:k] + p2[k:], p2[:k] + p1[k:]) for k in range(1, 10))
    assert (p1, p2) == (list(range(10)), list(range(100, 110)))


@pytest.mark.parametrize("rate", [0.0, 0.3, 1.0])
def test_ge_mutation(ge, rate):
    parent = [0, 5, 10, 255, 256] * 4
    child = ge.mutation(parent, 0, 256, rate)
    assert child is not parent and parent == [0, 5, 10, 255, 256] * 4 and all(0 <= c <= 256 for c in child)
    changed = sum(a != b for a, b in zip(parent, child))
    assert changed == {0.0: 0, 1.0: 20}.get(rate, changed) and (rate != 0.3 or 0 < changed < 20)
    assert ge.mutation([3, 3], 3, 3, 1.0) == [3, 3]  # no alternative value available


@pytest.mark.parametrize("cx, mut", [(0.0, 0.0), (1.0, 1.0)])
def test_ge_perturb(cfg, cx, mut):
    m = make_ge(cfg, cx_rate=cx, mutation_rate=mut)
    p1, p2 = [1] * 20, [2] * 20
    child = m.perturb(p1, p2)
    assert isinstance(child, GEIndividual) and child.fitness is None and child.genome is not p1
    assert (child.genome == p1) == (cx == 0.0)


@pytest.mark.parametrize("minimizing, best", [(True, 0), (False, 9)])
def test_ge_tournament_selection(cfg, minimizing, best):
    m = make_ge(cfg | {"minimizing_fitness": minimizing}, tournament_size=200)
    m.population = [GEIndividual([f], f) for f in range(10)]
    assert m.selection() == [best]


def test_ge_breed_keeps_size_and_elite(ge, problem):
    ge.evaluate(problem)
    elite = ge.best_individual
    ge.breed()
    assert len(ge.population) == 10 and ge.population[-1].genome == elite.genome
    assert ge.population[-1].fitness == elite.fitness


def test_ge_print_individual(ge, capsys):
    ge.print_individual(GEIndividual([0, 2, 0, 2, 1], 0.5))
    assert "ADD(x0, x1)" in capsys.readouterr().out


def test_ge_individual_serialization():
    ind = GEIndividual([1, 2])
    assert ind.serialize_genome() == [1, 2] and ind.fitness is None
    ind.deserialize_genome([3])
    assert ind.genome == [3]
