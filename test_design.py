"""
Реализация тестов, спроектированных в report_test_design_v2.txt

Демонстрируемый функционал:
  Assertions (6):  ==, isinstance, in, is None, len, np.testing.assert_array_equal
  Assumptions (2): pytest.importorskip, pytest.mark.skipif
  Mocking (3):     patch + side_effect, patch + return_value, MagicMock + assert_called
  Parameterized:   @pytest.mark.parametrize
  Matchers (4):    equal_to, has_length, greater_than, instance_of  (PyHamcrest)
"""

import os
import json
import pytest
import numpy as np
from unittest.mock import patch, MagicMock

from hamcrest import assert_that, equal_to, has_length, greater_than, instance_of

from utils.input_handlers import (
    prompt_int,
    prompt_int_list,
    prompt_choice,
)
# from utils.dataset_generation import generate_dataset
from torch.nn import Linear, Sequential, ReLU, Sigmoid, MSELoss, MAELoss
from torch.optim import SGD, AdamW


# ── Assumption 1: PyHamcrest (аналог Hamcrest в JUnit5) ──────────
hamcrest = pytest.importorskip(
    "hamcrest", reason="PyHamcrest is required for matcher-based assertions"
)

# ================================================================
#  Вспомогательные утилиты
# ================================================================

def _small_dataset(features):
    """Генерирует небольшой набор данных для ускорения тестов."""
    rng = np.random.default_rng(0)
    X_tr = rng.standard_normal((80, features))
    y_tr = rng.standard_normal((80, 1))
    X_te = rng.standard_normal((20, features))
    y_te = rng.standard_normal((20, 1))
    return X_tr, y_tr, X_te, y_te


# ================================================================
#  1. РАЗБИЕНИЕ НА КЛАССЫ ЭКВИВАЛЕНТНОСТИ  (Equivalence Partitioning)
# ================================================================

class TestEquivalencePartitioning:
    """Тесты TC-EP-01 .. TC-EP-11"""

    # ── prompt_int: допустимый класс EP-IN-1 ─────────────────────
    @pytest.mark.parametrize("raw,expected", [
        ("50", 50), ("1", 1), ("999", 999),
    ], ids=["mid", "low", "high"])
    def test_prompt_int_valid(self, raw, expected):
        """TC-EP-01: EP-IN-1, EP-OUT-1, EP-PROC-1, EP-PROC-5"""
        with patch('builtins.input', return_value=raw):
            result = prompt_int('', min_value=1, max_value=1000)
        assert result == expected                        # assertion 1: ==
        assert isinstance(result, int)                   # assertion 2: isinstance
        assert_that(result, instance_of(int))            # matcher 1: instance_of

    # ── prompt_int: недопустимые классы EP-IN-2..6 ───────────────
    @pytest.mark.parametrize("bad", [
        "0", "1500", "abc", "", "3.14",
    ], ids=["TC-EP-02_below", "TC-EP-03_above",
            "TC-EP-04_text", "TC-EP-05_empty", "TC-EP-06_float"])
    def test_prompt_int_invalid(self, bad, capsys):
        """TC-EP-02..06: EP-IN-2..6, EP-OUT-2, EP-PROC-2..4"""
        with patch('builtins.input', side_effect=[bad, "50"]):        # mock 1: side_effect
            result = prompt_int('', min_value=1, max_value=1000)
        assert result == 50
        assert 'Некорректный ввод' in capsys.readouterr().out       # assertion 3: in

    # ── prompt_int_list: допустимый класс ─────────────────────────
    def test_prompt_int_list_valid(self):
        """TC-EP-07: EP-IN-7/8, EP-OUT-3"""
        with patch('builtins.input', return_value="16 32 64"):
            result = prompt_int_list('')
        assert result == [16, 32, 64]
        assert_that(result, has_length(3))               # matcher 2: has_length

    # ── prompt_int_list: недопустимые классы ──────────────────────
    @pytest.mark.parametrize("bad", ["", "16 abc", "   "],
                             ids=["TC-EP-08", "TC-EP-09a", "TC-EP-09b"])
    def test_prompt_int_list_invalid(self, bad, capsys):
        """TC-EP-08/09: EP-IN-9..11, EP-OUT-4"""
        with patch('builtins.input', side_effect=[bad, "16"]):
            result = prompt_int_list('')
        assert_that(result, equal_to([16]))              # matcher 3: equal_to
        assert len(capsys.readouterr().out) > 0          # assertion 4: len

    # ── prompt_choice: допустимый + недопустимый ──────────────────
    def test_prompt_choice_valid(self):
        """TC-EP-10: EP-IN-12, EP-OUT-5"""
        with patch('builtins.input', return_value="2"):
            result = prompt_choice('', {'1', '2', '3', '4'})
        assert_that(result, equal_to("2"))

    def test_prompt_choice_invalid(self, capsys):
        """TC-EP-11: EP-IN-13/14, EP-OUT-6"""
        with patch('builtins.input', side_effect=["5", "3"]):
            result = prompt_choice('', {'1', '2', '3', '4'})
        assert result == "3"
        assert 'Некорректный ввод' in capsys.readouterr().out


# ================================================================
#  2. АНАЛИЗ ГРАНИЧНЫХ ЗНАЧЕНИЙ  (Boundary Value Analysis)
# ================================================================

class TestBoundaryValueAnalysis:
    """Тесты TC-BVA-01 .. TC-BVA-13"""

    # ── prompt_int(min=1, max=1000): граничные значения ───────────
    @pytest.mark.parametrize("raw,expected,valid", [
        ("0",    None, False),    # TC-BVA-01: BVA-IN-1
        ("1",    1,    True),     # TC-BVA-02: BVA-IN-2
        ("2",    2,    True),     # TC-BVA-03: BVA-IN-3
        ("999",  999,  True),     # TC-BVA-04: BVA-IN-4
        ("1000", 1000, True),     # TC-BVA-05: BVA-IN-5
        ("1001", None, False),    # TC-BVA-06: BVA-IN-6
    ], ids=["BVA-01_below", "BVA-02_low", "BVA-03_low+1",
            "BVA-04_high-1", "BVA-05_high", "BVA-06_above"])
    def test_epoch_boundary(self, raw, expected, valid, capsys):
        """TC-BVA-01..06: BVA-IN-1..6, BVA-PROC-1/2"""
        if valid:
            with patch('builtins.input', return_value=raw):
                r = prompt_int('', min_value=1, max_value=1000)
            assert r == expected
            assert_that(r, instance_of(int))
        else:
            with patch('builtins.input', side_effect=[raw, "500"]):
                r = prompt_int('', min_value=1, max_value=1000)
            assert r == 500
            assert len(capsys.readouterr().out) > 0

    # ── prompt_int(min=1, max=3): выбор номера модели ─────────────
    @pytest.mark.parametrize("raw,expected,valid", [
        ("0", None, False),   # TC-BVA-07
        ("1", 1,    True),    # TC-BVA-08
        ("3", 3,    True),    # TC-BVA-09
        ("4", None, False),   # TC-BVA-10
    ], ids=["BVA-07", "BVA-08", "BVA-09", "BVA-10"])
    def test_model_selection_boundary(self, raw, expected, valid):
        """TC-BVA-07..10: BVA-IN-7..10"""
        if valid:
            with patch('builtins.input', return_value=raw):
                assert_that(prompt_int('', min_value=1, max_value=3),
                            equal_to(expected))
        else:
            with patch('builtins.input', side_effect=[raw, "2"]):
                assert prompt_int('', min_value=1, max_value=3) == 2

    # ── prompt_int_list(exact_length=4): граница длины ────────────
    @pytest.mark.parametrize("raw,valid", [
        ("1 2 3",     False),   # TC-BVA-11
        ("1 2 3 4",   True),    # TC-BVA-12
        ("1 2 3 4 5", False),   # TC-BVA-13
    ], ids=["BVA-11_short", "BVA-12_exact", "BVA-13_long"])
    def test_exact_length_boundary(self, raw, valid):
        """TC-BVA-11..13: BVA-IN-11..13"""
        if valid:
            with patch('builtins.input', return_value=raw):
                r = prompt_int_list('', exact_length=4)
            assert_that(r, has_length(4))
            assert_that(r, equal_to([1, 2, 3, 4]))
        else:
            with patch('builtins.input', side_effect=[raw, "1 2 3 4"]):
                assert prompt_int_list('', exact_length=4) == [1, 2, 3, 4]


# ================================================================
#  3. ТЕСТИРОВАНИЕ ВЕТВЕЙ  (Branch Testing)
# ================================================================

class TestBranchTesting:
    """Тесты TC-BR-01 .. TC-BR-08"""

    # ── Assumption 2: Windows для тестов цвета консоли ────────────
    @pytest.mark.skipif(
        os.name != 'nt',
        reason="Console colour tests require Windows (os.name == 'nt')"
    )
    def test_windows_platform_assumption(self):
        """Assumption: платформа Windows"""
        assert os.name == 'nt'

    # ── createAndTrainModel ──────────────────────────────────────

    def test_br01_relu_sgd_mse_seed(self, tmp_path):
        """TC-BR-01: BR-01,03,05,08,10,12,13,15
        relu + SGD + MSE + seed задан"""
        inputs = ["3", "16 32", "1", "1", "42", "br01",
                  "1", "1", "1", "2", "", ""]
        # mock 3: MagicMock + assert_called_once_with
        mock_gen = MagicMock(return_value=_small_dataset(3))

        with patch('builtins.input', side_effect=inputs), \
             patch('utils.create_and_train_model.load_settings',
                   return_value={'path': str(tmp_path)}), \
             patch('utils.create_and_train_model.generate_dataset', mock_gen):
            from utils.create_and_train_model import createAndTrainModel
            createAndTrainModel()

        # Верификация вызова MagicMock
        mock_gen.assert_called_once_with(
            features=3, n_samples=50000, test_ratio=0.2, noise_std=0.001
        )

        cfg = json.loads((tmp_path / "br01" / "config.json").read_text())
        assert cfg['activation'] == 'relu'                           # BR-03
        assert cfg['seed'] == 42                                     # BR-01
        assert_that(cfg['hidden_layers'], equal_to([16, 32]))        # BR-05

        info = json.loads((tmp_path / "br01" / "learning_info.json").read_text())
        assert info['optimizer'] == 'SGD'                            # BR-13
        assert info['loss'] == 'MSELoss'                             # BR-12

    def test_br02_sigmoid_adamw_mae_noseed(self, tmp_path):
        """TC-BR-02: BR-02,04,05,08,10,11,14,15
        sigmoid + AdamW + MAE + seed не задан"""
        inputs = ["2", "8", "1", "2", "", "br02",
                  "1", "2", "2", "3", "", ""]

        with patch('builtins.input', side_effect=inputs), \
             patch('utils.create_and_train_model.load_settings',
                   return_value={'path': str(tmp_path)}), \
             patch('utils.create_and_train_model.generate_dataset',
                   return_value=_small_dataset(2)):
            from utils.create_and_train_model import createAndTrainModel
            createAndTrainModel()

        cfg = json.loads((tmp_path / "br02" / "config.json").read_text())
        assert cfg['activation'] == 'sigmoid'                        # BR-04
        assert cfg['seed'] is None                                   # assertion 5: is None  (BR-02)

        info = json.loads((tmp_path / "br02" / "learning_info.json").read_text())
        assert_that(info['optimizer'], equal_to('AdamW'))            # BR-14
        assert_that(info['loss'], equal_to('MAELoss'))               # BR-11

    def test_br03_no_training(self, tmp_path):
        """TC-BR-03: BR-01,03,05,08,09
        Отказ от обучения"""
        inputs = ["2", "4", "1", "1", "10", "br03", "2"]

        with patch('builtins.input', side_effect=inputs), \
             patch('utils.create_and_train_model.load_settings',
                   return_value={'path': str(tmp_path)}):
            from utils.create_and_train_model import createAndTrainModel
            createAndTrainModel()

        d = tmp_path / "br03"
        assert d.exists()
        assert (d / "config.json").exists()
        assert not (d / "learning_info.json").exists()               # BR-09: обучение не было

    def test_br04_settings_missing(self, capsys):
        """TC-BR-04: BR-07
        settings.json отсутствует"""
        inputs = ["1", "2", "1", "1", "", "br04"]

        with patch('builtins.input', side_effect=inputs), \
             patch('utils.create_and_train_model.load_settings',
                   return_value=None):                               # mock 2: return_value
            from utils.create_and_train_model import createAndTrainModel
            createAndTrainModel()

        assert 'Не удалось сохранить модель' in capsys.readouterr().out

    # ── useModel ─────────────────────────────────────────────────

    def test_br05_use_no_settings(self, capsys):
        """TC-BR-05: BR-16"""
        with patch('builtins.input', return_value=""), \
             patch('utils.use_model.load_settings', return_value=None):
            from utils.use_model import useModel
            useModel()
        assert 'Не найден файл settings.json' in capsys.readouterr().out

    def test_br06_use_no_directory(self, tmp_path, capsys):
        """TC-BR-06: BR-17,18"""
        with patch('builtins.input', return_value=""), \
             patch('utils.use_model.load_settings',
                   return_value={'path': str(tmp_path / "nonexistent")}):
            from utils.use_model import useModel
            useModel()
        assert 'Каталог с моделями не найден' in capsys.readouterr().out

    def test_br07_use_empty_directory(self, tmp_path, capsys):
        """TC-BR-07: BR-17,19,20"""
        with patch('builtins.input', return_value=""), \
             patch('utils.use_model.load_settings',
                   return_value={'path': str(tmp_path)}):
            from utils.use_model import useModel
            useModel()
        out = capsys.readouterr().out
        assert 'Нет сохранённых моделей' in out

    def test_br08_use_model_success(self, tmp_path, capsys):
        """TC-BR-08: BR-17,19,21,22,24
        Успешная загрузка и использование модели (activation=relu)"""
        md = tmp_path / "testmodel"
        md.mkdir()
        cfg = {
            'input_layer': 2,
            'hidden_layers': [4],
            'output_layer': 1,
            'activation': 'relu'
        }
        (md / "config.json").write_text(json.dumps(cfg))

        np.random.seed(0)
        l1, l2 = Linear(2, 4), Linear(4, 1)
        np.savez(str(md / "weights.npz"),
                 W_0=l1.weights, b_0=l1.bias,
                 W_1=l2.weights, b_1=l2.bias)

        inputs = ["1", "1 2", ""]
        with patch('builtins.input', side_effect=inputs), \
             patch('utils.use_model.load_settings',
                   return_value={'path': str(tmp_path)}):
            from utils.use_model import useModel
            useModel()

        assert 'Ответ:' in capsys.readouterr().out


# ================================================================
#  4. ТЕСТИРОВАНИЕ ПОТОКОВ ДАННЫХ  (Data Flow Testing)
# ================================================================

class TestDataFlowTesting:
    """Тесты TC-DF-01 .. TC-DF-04"""

    def test_df01_linear_full_cycle(self):
        """TC-DF-01: DF-25..30
        forward -> backward -> step -> zero_grad -> forward"""
        np.random.seed(0)
        layer = Linear(3, 2)
        model = Sequential(layer)
        opt = SGD(model, lr=0.01)
        x = np.array([[1.0, 2.0, 3.0]])
        target = np.array([[0.5, -0.5]])

        # forward  (DF-25: self.input = x,  DF-26: weights c-use)
        out = model(x)
        np.testing.assert_array_equal(layer.input, x)       # assertion 6: array_equal
        assert_that(out.shape[1], equal_to(2))

        # loss
        loss = MSELoss()(out, target)
        assert isinstance(loss.item(), float)
        assert_that(loss.item(), greater_than(0.0))          # matcher 4: greater_than

        # backward  (DF-27: weights in backward,  DF-29: grad_w defined)
        grad = loss.backward()
        model.backward(grad)
        old_w = layer.weights.copy()
        assert not np.all(layer.grad_w == 0)                 # grad_w is non-zero

        # step  (DF-28: weights updated,  DF-29: grad_w c-use in step)
        opt.step()
        assert not np.array_equal(layer.weights, old_w)      # weights changed

        # zero_grad  (DF-30: grad killed)
        opt.zero_grad()
        assert np.all(layer.grad_w == 0)

        # second forward with updated weights  (DF-28 c-use)
        out2 = model(np.array([[4.0, 5.0, 6.0]]))
        assert out2.shape == (1, 2)

    def test_df02_full_flow_relu(self, tmp_path):
        """TC-DF-02: DF-01..06, DF-08..24
        Полный поток данных createAndTrainModel (relu, SGD, MSE, seed=42)"""
        inputs = ["3", "16 32", "1", "1", "42", "df02",
                  "1", "1", "1", "2", "", ""]
        mock_gen = MagicMock(return_value=_small_dataset(3))

        with patch('builtins.input', side_effect=inputs), \
             patch('utils.create_and_train_model.load_settings',
                   return_value={'path': str(tmp_path)}), \
             patch('utils.create_and_train_model.generate_dataset', mock_gen):
            from utils.create_and_train_model import createAndTrainModel
            createAndTrainModel()

        # DF-02: input_size -> features в generate_dataset
        mock_gen.assert_called_once_with(
            features=3, n_samples=50000, test_ratio=0.2, noise_std=0.001
        )

        d = tmp_path / "df02"
        cfg = json.loads((d / "config.json").read_text())
        assert cfg['input_layer'] == 3                # DF-03: input_size -> config
        assert cfg['hidden_layers'] == [16, 32]       # DF-05: hidden_layers -> config
        assert cfg['activation'] == 'relu'            # DF-08: activation_name -> config
        assert cfg['seed'] == 42                      # DF-11: seed -> config

        # DF-21..24: path -> создание каталога, запись файлов
        assert (d / "config.json").exists()
        assert (d / "weights.npz").exists()
        assert (d / "learning_info.json").exists()

        info = json.loads((d / "learning_info.json").read_text())
        assert info['optimizer'] == 'SGD'             # DF-20: optimizer -> learning_info
        assert info['loss'] == 'MSELoss'              # DF-16/17: loss_fn c-use
        assert isinstance(info['test'], float)        # DF-26: y_pred(test) -> loss

    def test_df03_sigmoid_branch(self, tmp_path):
        """TC-DF-03: DF-07 (sigmoid p-use)"""
        inputs = ["2", "4", "1", "2", "10", "df03",
                  "1", "1", "1", "1", "", ""]

        with patch('builtins.input', side_effect=inputs), \
             patch('utils.create_and_train_model.load_settings',
                   return_value={'path': str(tmp_path)}), \
             patch('utils.create_and_train_model.generate_dataset',
                   return_value=_small_dataset(2)):
            from utils.create_and_train_model import createAndTrainModel
            createAndTrainModel()

        cfg = json.loads((tmp_path / "df03" / "config.json").read_text())
        assert_that(cfg['activation'], equal_to('sigmoid'))

    def test_df04_no_seed(self, tmp_path):
        """TC-DF-04: DF-09 (p-use: seed is None), DF-11 (c-use: config)"""
        inputs = ["2", "4", "1", "1", "", "df04",
                  "1", "1", "1", "1", "", ""]

        with patch('builtins.input', side_effect=inputs), \
             patch('utils.create_and_train_model.load_settings',
                   return_value={'path': str(tmp_path)}), \
             patch('utils.create_and_train_model.generate_dataset',
                   return_value=_small_dataset(2)):
            from utils.create_and_train_model import createAndTrainModel
            createAndTrainModel()

        cfg = json.loads((tmp_path / "df04" / "config.json").read_text())
        assert cfg['seed'] is None                    # DF-09: seed is None -> True
