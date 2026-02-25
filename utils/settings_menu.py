import os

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

        match input():
            case '1':
                changePath()
            case '2':
                changeTextColor()
            case '3':
                changeBackgroundColor()
            case '4':
                return
            

def changePath():
    return

def changeTextColor():
    while (True):
        if os.name == 'nt':
            print("Коды цветов: 0-Черный, 1-Синий, 2-Зеленый, 3-Голубой")
            print("             4-Красный, 5-Фиолетовый, 6-Желтый, 7-Белый")

            color = input("Введите код цвета текста (0-7): ")
            if color in "01234567":
                # Брать bg_color из своего JSON, не меняя env
                bg_color = os.environ.get('CONSOLE_BG', '0')
                if color == bg_color:
                    print('Выбранный цвет совпадает с цветом фона')
                else:
                    os.system(f'color {bg_color}{color}')
                    # Сохранение нового значения в JSON
                    return
            else:
                print("Неверный код цвета")
        else:
            print("Смена цвета текста не поддерживается на этой ОС")
            input("Нажмите любую клавишу для выхода в главное меню")
            return
        
def changeBackgroundColor():
    while (True):
        if os.name == 'nt':
            print("Коды цветов: 0-Черный, 1-Синий, 2-Зеленый, 3-Голубой")
            print("             4-Красный, 5-Фиолетовый, 6-Желтый, 7-Белый")

            color = input("Введите код цвета фона (0-7): ")
            if color in "01234567":
                # Брать bg_color из своего JSON, не меняя env
                text_color = os.environ.get('CONSOLE_TEXT', '7')
                if color == text_color:
                    print('Выбранный цвет совпадает с цветом фона')
                else:
                    os.system(f'color {color}{text_color}')
                    # Сохранение нового значения в JSON
                    return
            else:
                print("Неверный код цвета")
        else:
            print("Смена цвета текста не поддерживается на этой ОС")
            input("Нажмите любую клавишу для выхода в главное меню")
            return
        

if __name__ == '__main__':
    changeSettings()