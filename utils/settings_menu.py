import os
import json
from .input_handlers import prompt_choice, prompt_pause, prompt_text

def changeSettings():
    while (True):
        os.system('cls' if os.name == 'nt' else 'clear')

        print('Настройки')
        print('='*40)
        print()

        print('1 - Изменить путь сохранения моделей')
        print('2 - Изменить цвет текста')
        print('3 - Изменить цвет консоли')
        print('-'*20)
        print('4 - Вернуться в главное меню')

        match prompt_choice('', {'1', '2', '3', '4'}):
            case '1':
                _changePath()
            case '2':
                _changeTextColor()
            case '3':
                _changeBackgroundColor()
            case '4':
                return
            

def load_settings():
    """Загружает настройки из settings.json"""
    settings_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'settings.json')
    try:
        with open(settings_path, 'r', encoding='utf-8') as f:
            settings = json.load(f)
        return settings
    except (FileNotFoundError, json.JSONDecodeError):
        return None

def _save_settings(settings):
    """Сохраняет настройки в settings.json"""
    settings_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'settings.json')
    try:
        with open(settings_path, 'w', encoding='utf-8') as f:
            json.dump(settings, f, indent=2, ensure_ascii=False)
        return True
    except Exception:
        # print(f"Ошибка при сохранении настроек: {e}")
        return False

def _changePath():
    try:
        settings = load_settings()
        if settings is None:
            print("Ошибка: не удалось загрузить settings.json")
            prompt_pause("Нажмите любую клавишу для выхода")
            return
        
        print(f"Текущий путь сохранения моделей: {settings.get('path', './models')}")
        new_path = prompt_text("Введите новый путь (или нажмите Enter для отмены): ")
        
        if new_path:
            settings['path'] = new_path
            if _save_settings(settings):
                print("Путь успешно изменен")
            else:
                print("Ошибка при сохранении пути")
        prompt_pause("Нажмите любую клавишу для продолжения")
    except Exception as e:
        print(f"Ошибка: {e}")
        prompt_pause("Нажмите любую клавишу для выхода")

def _changeTextColor():
    if os.name != 'nt':
        print("Смена цвета текста не поддерживается на этой ОС")
        prompt_pause("Нажмите любую клавишу для выхода в главное меню")
        return
    
    settings = load_settings()
    if settings is None:
        print("Ошибка: не удалось загрузить settings.json")
        prompt_pause("Нажмите любую клавишу для выхода")
        return
    
    bg_color = settings.get('bg_color', '0')
    if bg_color not in "01234567":
        print("Ошибка: неверный цвет фона в settings.json")
        prompt_pause("Нажмите любую клавишу для выхода")
        return
    
    while True:
        os.system('cls')
        print("Коды цветов: 0-Черный, 1-Синий, 2-Зеленый, 3-Голубой")
        print("             4-Красный, 5-Фиолетовый, 6-Желтый, 7-Белый")
        
        color = prompt_text("Введите код цвета текста (0-7) или нажмите Enter для выхода: ")
        
        if not color:
            return
        
        if color not in "01234567":
            print("Неверный код цвета")
            prompt_pause("Нажмите любую клавишу для продолжения")
            continue
        
        if color == bg_color:
            print('Выбранный цвет совпадает с цветом фона')
            prompt_pause("Нажмите любую клавишу для продолжения")
            continue
        
        os.system(f'color {bg_color}{color}')
        settings['text_color'] = color
        
        if _save_settings(settings):
            print("Цвет текста успешно изменен")
            prompt_pause("Нажмите любую клавишу для выхода")
            return
        else:
            print("Ошибка при сохранении цвета")
            prompt_pause("Нажмите любую клавишу для выхода")
            return

def _changeBackgroundColor():
    if os.name != 'nt':
        print("Смена цвета консоли не поддерживается на этой ОС")
        prompt_pause("Нажмите любую клавишу для выхода в главное меню")
        return
    
    settings = load_settings()
    if settings is None:
        print("Ошибка: не удалось загрузить settings.json")
        prompt_pause("Нажмите любую клавишу для выхода")
        return
    
    text_color = settings.get('text_color', '7')
    if text_color not in "01234567":
        print("Ошибка: неверный цвет текста в settings.json")
        prompt_pause("Нажмите любую клавишу для выхода")
        return
    
    while True:
        os.system('cls')
        print("Коды цветов: 0-Черный, 1-Синий, 2-Зеленый, 3-Голубой")
        print("             4-Красный, 5-Фиолетовый, 6-Желтый, 7-Белый")
        
        color = prompt_text("Введите код цвета фона (0-7) или нажмите Enter для выхода: ")
        
        if not color:
            return
        
        if color not in "01234567":
            print("Неверный код цвета")
            prompt_pause("Нажмите любую клавишу для продолжения")
            continue
        
        if color == text_color:
            print('Выбранный цвет совпадает с цветом текста')
            prompt_pause("Нажмите любую клавишу для продолжения")
            continue
        
        os.system(f'color {color}{text_color}')
        settings['bg_color'] = color
        
        if _save_settings(settings):
            print("Цвет фона успешно изменен")
            prompt_pause("Нажмите любую клавишу для выхода")
            return
        else:
            print("Ошибка при сохранении цвета")
            prompt_pause("Нажмите любую клавишу для выхода")
            return
        

if __name__ == '__main__':
    changeSettings()