"""Tests for the input data saved with a fit (fit.data)"""

import json
import os
import shutil
import tempfile

import pytest

from cmdstanpy.model import CmdStanModel
from cmdstanpy.stanfit import from_output_files

HERE = os.path.dirname(os.path.abspath(__file__))
DATAFILES_PATH = os.path.join(HERE, 'data')

BERNOULLI_DATA = {"N": 10, "y": [0, 1, 0, 0, 0, 0, 0, 0, 0, 1]}


@pytest.fixture(scope='module', name='bernoulli_model')
def fixture_bernoulli_model() -> CmdStanModel:
    return CmdStanModel(
        stan_file=os.path.join(DATAFILES_PATH, 'bernoulli.stan')
    )


def test_dict_data_is_saved_next_to_outputs(
    bernoulli_model: CmdStanModel,
) -> None:
    fit = bernoulli_model.sample(
        data=BERNOULLI_DATA,
        chains=2,
        iter_warmup=100,
        iter_sampling=100,
        show_progress=False,
    )
    out_dir = os.path.dirname(fit.csv_files[0])
    data_files = [f for f in os.listdir(out_dir) if f.endswith('_data.json')]
    assert len(data_files) == 1
    with open(os.path.join(out_dir, data_files[0])) as f:
        assert json.load(f) == BERNOULLI_DATA
    assert fit.data == BERNOULLI_DATA


def test_data_is_read_lazily(bernoulli_model: CmdStanModel) -> None:
    fit = bernoulli_model.optimize(data=BERNOULLI_DATA)
    assert fit._data is None
    assert fit.data == BERNOULLI_DATA
    cached = fit._data
    assert cached is not None
    assert fit.data is cached


@pytest.mark.parametrize(
    'method, kwargs',
    [
        ('optimize', {}),
        ('variational', {'require_converged': False, 'seed': 12345}),
        ('pathfinder', {}),
        ('laplace_sample', {}),
    ],
)
def test_data_for_single_file_fits(
    bernoulli_model: CmdStanModel, method: str, kwargs: dict
) -> None:
    fit = getattr(bernoulli_model, method)(data=BERNOULLI_DATA, **kwargs)
    assert fit.data == BERNOULLI_DATA


def test_data_for_generate_quantities(bernoulli_model: CmdStanModel) -> None:
    fit = bernoulli_model.sample(
        data=BERNOULLI_DATA,
        chains=1,
        iter_warmup=100,
        iter_sampling=100,
        show_progress=False,
    )
    ppc = CmdStanModel(
        stan_file=os.path.join(DATAFILES_PATH, 'bernoulli_ppc.stan')
    )
    gq = ppc.generate_quantities(data=BERNOULLI_DATA, previous_fit=fit)
    assert gq.data == BERNOULLI_DATA


def test_data_file_is_not_copied(bernoulli_model: CmdStanModel) -> None:
    data_file = os.path.join(DATAFILES_PATH, 'bernoulli.data.json')
    fit = bernoulli_model.optimize(data=data_file)
    out_dir = os.path.dirname(fit.csv_file)
    assert not [f for f in os.listdir(out_dir) if f.endswith('_data.json')]
    with open(data_file) as f:
        assert fit.data == json.load(f)


def test_no_data() -> None:
    model = CmdStanModel(
        stan_file=os.path.join(DATAFILES_PATH, 'datagen_poisson_glm.stan')
    )
    fit = model.sample(
        chains=1,
        iter_warmup=10,
        iter_sampling=10,
        fixed_param=True,
        show_progress=False,
    )
    assert fit.data is None


def test_data_after_save_output_files(bernoulli_model: CmdStanModel) -> None:
    fit = bernoulli_model.sample(
        data=BERNOULLI_DATA,
        chains=2,
        iter_warmup=100,
        iter_sampling=100,
        show_progress=False,
    )
    with tempfile.TemporaryDirectory() as out_dir:
        fit.save_output_files(out_dir)
        assert [f for f in os.listdir(out_dir) if f.endswith('_data.json')]
        assert fit.data == BERNOULLI_DATA

        loaded = from_output_files(out_dir)
        assert loaded.data == BERNOULLI_DATA


def test_save_output_files_leaves_user_data_file(
    bernoulli_model: CmdStanModel,
) -> None:
    with tempfile.TemporaryDirectory() as run_dir:
        data_file = os.path.join(run_dir, 'my_data.json')
        shutil.copy(
            os.path.join(DATAFILES_PATH, 'bernoulli.data.json'), data_file
        )
        fit = bernoulli_model.optimize(data=data_file, output_dir=run_dir)
        with tempfile.TemporaryDirectory() as out_dir:
            fit.save_output_files(out_dir)
            assert os.path.exists(data_file)
            assert 'my_data.json' not in os.listdir(out_dir)
            data = fit.data
            assert data is not None and data["N"] == 10


def test_missing_data_file_raises(bernoulli_model: CmdStanModel) -> None:
    with tempfile.TemporaryDirectory() as run_dir:
        data_file = os.path.join(run_dir, 'my_data.json')
        shutil.copy(
            os.path.join(DATAFILES_PATH, 'bernoulli.data.json'), data_file
        )
        fit = bernoulli_model.optimize(data=data_file)
        os.remove(data_file)
        with pytest.raises(FileNotFoundError, match='does not exist'):
            _ = fit.data
