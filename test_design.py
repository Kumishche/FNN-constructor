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
    prompt_optional_int,
    prompt_non_empty
)
from torch.nn import Linear, Sequential, MSELoss
from torch.optim import SGD
from main import main


hamcrest = pytest.importorskip(
    "hamcrest", reason="PyHamcrest обязателен для запуска тестов!"
)


def _small_dataset(features):
    rng = np.random.default_rng(0)
    X_tr = rng.standard_normal((80, features))
    y_tr = rng.standard_normal((80, 1))
    X_te = rng.standard_normal((20, features))
    y_te = rng.standard_normal((20, 1))
    return X_tr, y_tr, X_te, y_te




# ================================================================
#  1. РАЗБИЕНИЕ НА КЛАССЫ ЭКВИВАЛЕНТНОСТИ 
# ================================================================

class TestEquivalencePartitioning:
    @pytest.mark.parametrize("raw,expected", [
        ("500", 500)
    ])
    def test_prompt_int_valid(self, raw, expected):
        with patch('builtins.input', return_value=raw):
            result = prompt_int('', min_value=1, max_value=1000)
        assert result == expected                       
        assert isinstance(result, int)                  
        assert_that(result, instance_of(int))            


    @pytest.mark.parametrize("bad", [
        "-1100", "1100", "abc", "", "3.14",
    ])
    def test_prompt_int_invalid(self, bad, capsys):
        with patch('builtins.input', side_effect=[bad, "50"]):        
            result = prompt_int('', min_value=1, max_value=1000)
        assert result == 50
        assert 'Некорректный ввод' in capsys.readouterr().out


    def test_prompt_int_list_valid(self):
        with patch('builtins.input', return_value="16 32 64"):
            result = prompt_int_list('', min_length=1, max_length=3)
        assert result == [16, 32, 64]
        assert_that(result, has_length(3))        


    @pytest.mark.parametrize("bad", ["16 32 64 128", "", "16 abc 32", "16.4"])
    def test_prompt_int_list_invalid(self, bad, capsys):
        with patch('builtins.input', side_effect=[bad, "16"]):
            result = prompt_int_list('', min_length=1, max_length=3)
        assert_that(result, equal_to([16]))             
        assert 'Некорректный ввод, повторите' in capsys.readouterr().out


    def test_prompt_int_list_exact_valid(self):
        with patch('builtins.input', return_value="16 32 64"):
            result = prompt_int_list('', exact_length=3)
        assert result == [16, 32, 64]
        assert_that(result, has_length(3))    


    @pytest.mark.parametrize("bad", ["", "1 1 1 1"])
    def test_prompt_int_list_exact_invalid(self, bad, capsys):
        with patch('builtins.input', side_effect=[bad, "1 1 1"]):
            result = prompt_int_list('', exact_length=3)
        assert_that(result, equal_to([1, 1, 1]))             
        assert 'Некорректный ввод, повторите' in capsys.readouterr().out


    def test_prompt_choice_valid(self):
        with patch('builtins.input', return_value="1"):
            result = prompt_choice('', {'1', '2', '3', '4'})
        assert_that(result, equal_to("1"))


    def test_prompt_choice_invalid(self, capsys):
        with patch('builtins.input', side_effect=["5", "3"]):
            result = prompt_choice('', {'1', '2', '3', '4'})
        assert result == "3"
        assert 'Некорректный ввод' in capsys.readouterr().out


    def test_prompt_optionam_valid(self):
        with patch('builtins.input', return_value='1'):
            result = prompt_optional_int('')
        assert result == 1
    def test_prompt_optionam_valid2(self):
        with patch('builtins.input', return_value=''):
            result = prompt_optional_int('')
        assert result is None


    @pytest.mark.parametrize("bad", ["abs", "3.52"])
    def test_prompt_optionam_invalid(self, bad, capsys):
        with patch('builtins.input', side_effect=[bad, "16"]):
            result = prompt_optional_int('')
        assert_that(result, equal_to(16))             
        assert 'Некорректный ввод, повторите' in capsys.readouterr().out


    def test_prompt_non_empty_valid(self):
        with patch('builtins.input', return_value='test'):
            result = prompt_non_empty('')
        assert result == 'test'


    @pytest.mark.parametrize("bad", [""])
    def test_prompt_non_empty_invalid(self, bad, capsys):
        with patch('builtins.input', side_effect=[bad, "16"]):
            result = prompt_non_empty('')
        assert_that(result, equal_to('16'))             
        assert 'Некорректный ввод, повторите' in capsys.readouterr().out




# ================================================================
#  2. АНАЛИЗ ГРАНИЧНЫХ ЗНАЧЕНИЙ 
# ================================================================

class TestBoundaryValueAnalysis:
    @pytest.mark.parametrize("raw,expected,valid", [
        ("0",    None, False),    
        ("1",    1,    True),    
        ("2",    2,    True),     
        ("999",  999,  True),     
        ("1000", 1000, True),    
        ("1001", None, False),   
    ])
    def test_epoch_boundary(self, raw, expected, valid, capsys):
        if valid:
            with patch('builtins.input', return_value=raw):
                r = prompt_int('', min_value=1, max_value=1000)
            assert r == expected
            assert_that(r, instance_of(int))
        else:
            with patch('builtins.input', side_effect=[raw, "500"]):
                r = prompt_int('', min_value=1, max_value=1000)
            assert r == 500
            assert 'Некорректный ввод, повторите' in capsys.readouterr().out


    @pytest.mark.parametrize("raw,valid", [
        ("1 2 3",     False),  
        ("1 2 3 4",   True),   
        ("1 2 3 4 5", False),  
    ])
    def test_length_boundary_exact(self, raw, valid, capsys):
        if valid:
            with patch('builtins.input', return_value=raw):
                r = prompt_int_list('', exact_length=4)
            assert_that(r, has_length(4))
            assert_that(r, equal_to([1, 2, 3, 4]))
        else:
            with patch('builtins.input', side_effect=[raw, "1 2 3 4"]):
                r = prompt_int_list('', exact_length=4) 
            assert r == [1, 2, 3, 4]
            assert 'Некорректный ввод, повторите' in capsys.readouterr().out
             

    @pytest.mark.parametrize("raw,valid", [
        ("",        False),  
        ("1",       True),   
        ("1 2",     True),  
        ("1 2 3",   True),  
        ("1 2 3 4", False),  
    ])
    def test_length_boundary(self, raw, valid, capsys):
        if valid:
            with patch('builtins.input', return_value=raw):
                r = prompt_int_list('', min_length=1, max_length=3)
            assert len(r) <= 3 and len(r) >= 1
        else:
            with patch('builtins.input', side_effect=[raw, "1 2 3"]):
                r = prompt_int_list('', min_length=1, max_length=3)
            assert r == [1, 2, 3]
            assert 'Некорректный ввод, повторите' in capsys.readouterr().out


    @pytest.mark.parametrize("raw,valid", [
        ("0", False),  
        ("1", True),   
        ("2", True),  
        ("3", True),  
        ("4", True), 
        ("5", False),   
    ])
    def test_choice(self, raw, valid, capsys):
        if valid:
            with patch('builtins.input', return_value=raw):
                r = prompt_choice('', choices={'1', '2', '3', '4'})
            assert_that(r, has_length(1))
            assert r in '1234'
        else:
            with patch('builtins.input', side_effect=[raw, "1"]):
                r = prompt_choice('', choices={'1', '2', '3', '4'})
            assert r == '1'
            assert 'Некорректный ввод, повторите' in capsys.readouterr().out




# ================================================================
#  3. ТЕСТИРОВАНИЕ ВЕТВЕЙ
# ================================================================

class TestBranchTesting:
    @pytest.mark.skipif(
        os.name != 'nt',
        reason="Для тестирования цветов консоли необходима ОС Windows"
    )
    def test_windows_platform_assumption(self):
        assert os.name == 'nt'


    def test_br01_relu_sgd_mse_seed(self, tmp_path):
        inputs = ["3", "16 32", "1", "1", "52", "test1",
                  "1", "1", "1", "1", "", ""]
        mock_gen = MagicMock(return_value=_small_dataset(3))

        with patch('builtins.input', side_effect=inputs), \
             patch('utils.create_and_train_model.load_settings',
                   return_value={'path': str(tmp_path)}), \
             patch('utils.create_and_train_model.generate_dataset', mock_gen):
            from utils.create_and_train_model import createAndTrainModel
            createAndTrainModel()

        mock_gen.assert_called_once_with(
            features=3, n_samples=50000, test_ratio=0.2, noise_std=0.001
        )

        cfg = json.loads((tmp_path / "test1" / "config.json").read_text())
        assert cfg['activation'] == 'relu'                           
        assert cfg['seed'] == 52                                     
        assert_that(cfg['hidden_layers'], equal_to([16, 32]))        

        info = json.loads((tmp_path / "test1" / "learning_info.json").read_text())
        assert info['optimizer'] == 'SGD'                          
        assert info['loss'] == 'MSELoss'                           


    def test_br02_sigmoid_adamw_mae_noseed(self, tmp_path):
        inputs = ["2", "8", "1", "2", "", "test2",
                  "1", "2", "2", "1", "", ""]

        with patch('builtins.input', side_effect=inputs), \
             patch('utils.create_and_train_model.load_settings',
                   return_value={'path': str(tmp_path)}), \
             patch('utils.create_and_train_model.generate_dataset',
                   return_value=_small_dataset(2)):
            from utils.create_and_train_model import createAndTrainModel
            createAndTrainModel()

        cfg = json.loads((tmp_path / "test2" / "config.json").read_text())
        assert cfg['activation'] == 'sigmoid'                       
        assert cfg['seed'] is None                                  

        info = json.loads((tmp_path / "test2" / "learning_info.json").read_text())
        assert_that(info['optimizer'], equal_to('AdamW'))            
        assert_that(info['loss'], equal_to('MAELoss'))              


    def test_br03_no_training(self, tmp_path):
        inputs = ["2", "4", "1", "1", "52", "test03", "2"]

        with patch('builtins.input', side_effect=inputs), \
             patch('utils.create_and_train_model.load_settings',
                   return_value={'path': str(tmp_path)}):
            from utils.create_and_train_model import createAndTrainModel
            createAndTrainModel()

        d = tmp_path / "test03"
        assert d.exists()
        assert (d / "config.json").exists()
        assert not (d / "learning_info.json").exists()             


    def test_br04_settings_missing(self, capsys):
        inputs = ["1", "2", "1", "1", "", "test04", "2"]

        with patch('builtins.input', side_effect=inputs), \
             patch('utils.create_and_train_model.load_settings',
                   return_value=None):                              
            from utils.create_and_train_model import createAndTrainModel
            createAndTrainModel()

        assert 'Ошибка при чтении файла settings.json' in capsys.readouterr().out


    def test_br05_use_no_settings(self, capsys):
        with patch('builtins.input', return_value=""), \
             patch('utils.use_model.load_settings', return_value=None):
            from utils.use_model import useModel
            useModel()
        assert 'Не найден файл settings.json' in capsys.readouterr().out


    def test_br06_use_no_directory(self, tmp_path, capsys):
        with patch('builtins.input', return_value=""), \
             patch('utils.use_model.load_settings',
                   return_value={'path': str(tmp_path / "nonexistent")}):
            from utils.use_model import useModel
            useModel()
        assert 'Каталог с моделями не найден' in capsys.readouterr().out


    def test_br07_use_empty_directory(self, tmp_path, capsys):
        with patch('builtins.input', return_value=""), \
             patch('utils.use_model.load_settings',
                   return_value={'path': str(tmp_path)}):
            from utils.use_model import useModel
            useModel()
        out = capsys.readouterr().out
        assert 'Нет сохранённых моделей' in out


    def test_br08_use_model_success(self, tmp_path, capsys):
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

        assert 'Получен ответ:' in capsys.readouterr().out


    def test_br9_main_no_settings(self, capsys):
        with patch('main.load_settings', return_value=None), \
             patch('main.prompt_choice', return_value='4'):
            main()
        assert 'Консольное приложение' in capsys.readouterr().out


    def test_br10_main_menu_1(self, capsys):
        with patch('main.load_settings', return_value=None), \
             patch('main.prompt_choice', side_effect=['1', '4']), \
             patch('main.useModel') as use_model_mock:
            main()
        use_model_mock.assert_called_once()
        assert 'Консольное приложение' in capsys.readouterr().out


    def test_br11_main_menu_2(self, capsys):
        with patch('main.load_settings', return_value=None), \
             patch('main.prompt_choice', side_effect=['2', '4']), \
             patch('main.createAndTrainModel') as create_mock:
            main()
        create_mock.assert_called_once()
        assert 'Консольное приложение' in capsys.readouterr().out
    

    def test_br12_main_menu_3(self, capsys):
        with patch('main.load_settings', return_value=None), \
             patch('main.prompt_choice', side_effect=['3', '4']), \
             patch('main.changeSettings') as settings_mock:
            main()
        settings_mock.assert_called_once()
        assert 'Консольное приложение' in capsys.readouterr().out

    
    def test_br13_main_menu_4(self, capsys):
        with patch('main.load_settings', return_value=None), \
             patch('main.prompt_choice', return_value='4'), \
             patch('main.useModel') as use_model_mock, \
             patch('main.createAndTrainModel') as create_mock, \
             patch('main.changeSettings') as settings_mock:
            main()
        use_model_mock.assert_not_called()
        create_mock.assert_not_called()
        settings_mock.assert_not_called()
        assert 'Консольное приложение' in capsys.readouterr().out
    



# ================================================================
#  4. ТЕСТИРОВАНИЕ ПОТОКОВ ДАННЫХ  (Data Flow Testing)
# ================================================================

class TestDataFlowTesting:
    def test_df01_linear_full_cycle(self):
        np.random.seed(0)
        layer = Linear(3, 2)
        model = Sequential(layer)
        opt = SGD(model)
        x = np.array([[1.0, 2.0, 3.0]])
        target = np.array([[0.5, -0.5]])

        out = model(x)
        np.testing.assert_array_equal(layer.input, x)  
        assert_that(out.shape[1], equal_to(2))

        loss = MSELoss()(out, target)
        assert isinstance(loss.item(), float)
        assert_that(loss.item(), greater_than(0.0))        

        grad = loss.backward()
        model.backward(grad)
        old_w = layer.weights.copy()
        assert not np.all(layer.grad_w == 0)      

        opt.step()
        assert not np.array_equal(layer.weights, old_w)    

        opt.zero_grad()
        assert np.all(layer.grad_w == 0)

        out2 = model(np.array([[4.0, 5.0, 6.0]]))
        assert out2.shape == (1, 2)


    def test_df02_full_flow_relu(self, tmp_path):
        inputs = ["3", "16 32", "1", "1", "52", "test5",
                  "1", "1", "1", "1", "", ""]
        mock_gen = MagicMock(return_value=_small_dataset(3))

        with patch('builtins.input', side_effect=inputs), \
             patch('utils.create_and_train_model.load_settings',
                   return_value={'path': str(tmp_path)}), \
             patch('utils.create_and_train_model.generate_dataset', mock_gen):
            from utils.create_and_train_model import createAndTrainModel
            createAndTrainModel()

        d = tmp_path / "test5"
        cfg = json.loads((d / "config.json").read_text())
        assert cfg['input_layer'] == 3                
        assert cfg['hidden_layers'] == [16, 32]       
        assert cfg['activation'] == 'relu'           
        assert cfg['seed'] == 52                     

        assert (d / "config.json").exists()
        assert (d / "weights.npz").exists()
        assert (d / "learning_info.json").exists()

        info = json.loads((d / "learning_info.json").read_text())
        assert info['optimizer'] == 'SGD'            
        assert info['loss'] == 'MSELoss'              
        assert isinstance(info['test'], float)       


    def test_df03_sigmoid_branch(self, tmp_path):
        inputs = ["2", "4", "1", "2", "10", "test6",
                  "1", "1", "1", "1", "", ""]

        with patch('builtins.input', side_effect=inputs), \
             patch('utils.create_and_train_model.load_settings',
                   return_value={'path': str(tmp_path)}), \
             patch('utils.create_and_train_model.generate_dataset',
                   return_value=_small_dataset(2)):
            from utils.create_and_train_model import createAndTrainModel
            createAndTrainModel()

        cfg = json.loads((tmp_path / "test6" / "config.json").read_text())
        assert_that(cfg['activation'], equal_to('sigmoid'))
 

    def test_df04_no_seed(self, tmp_path):
        inputs = ["2", "4", "1", "1", "", "test7",
                  "1", "1", "1", "1", "", ""]

        with patch('builtins.input', side_effect=inputs), \
             patch('utils.create_and_train_model.load_settings',
                   return_value={'path': str(tmp_path)}), \
             patch('utils.create_and_train_model.generate_dataset',
                   return_value=_small_dataset(2)):
            from utils.create_and_train_model import createAndTrainModel
            createAndTrainModel()

        cfg = json.loads((tmp_path / "test7" / "config.json").read_text())
        assert cfg['seed'] is None              
