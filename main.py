import os

from utils.input_handlers import prompt_choice
from utils.settings_menu import changeSettings, load_settings
from utils.use_model import useModel
from utils.create_and_train_model import createAndTrainModel


def main():

    settings = load_settings()
    if settings:
        bg_color = settings.get('bg_color', '0')
        text_color = settings.get('text_color', '7')
        os.system(f'color {bg_color}{text_color}')

    while (True):
        print("Консольное приложение")
        print("для работы с нейронными сетями")
        print('='*40)
        print()

        print('1 - Использовать модель')
        print('2 - Создать (загрузить) и обучить модель')
        print('3 - Настройки')
        print('4 - Выйти')

        response = prompt_choice('', {'1', '2', '3', '4'})
        match response:
            case '1':
                useModel()
            case '2':
                createAndTrainModel()
            case '3':
                changeSettings()
            case '4':
                return
        os.system('cls' if os.name == 'nt' else 'clear')
            


if __name__ == '__main__':
    main()