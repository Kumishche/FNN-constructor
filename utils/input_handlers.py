def prompt_choice(prompt, choices, error_message='Некорректный ввод, повторите: '):
    while True:
        value = input(prompt).strip().lower()
        if value in choices:
            return value
        print(error_message)


def prompt_int(prompt, min_value=None, max_value=None, error_message='Некорректный ввод, повторите: '):
    while True:
        raw_value = input(prompt).strip()
        try:
            value = int(raw_value)
        except ValueError:
            print(error_message)
            continue

        if min_value is not None and value < min_value:
            print(error_message)
            continue
        if max_value is not None and value > max_value:
            print(error_message)
            continue
        return value


def prompt_int_list(prompt, min_length=1, max_length=None, exact_length=None, error_message='Некорректный ввод, повторите: '):
    while True:
        raw_value = input(prompt).strip()
        if not raw_value:
            print(error_message)
            continue

        parts = raw_value.split()
        try:
            values = [int(part) for part in parts]
        except ValueError:
            print(error_message)
            continue

        if exact_length is not None and len(values) != exact_length:
            print(error_message)
            continue
        if len(values) < min_length:
            print(error_message)
            continue
        if max_length is not None and len(values) > max_length:
            print(error_message)
            continue

        return values


def prompt_optional_int(prompt, error_message='Некорректный ввод, повторите: '):
    while True:
        raw_value = input(prompt)
        if raw_value:
            raw_value = raw_value.strip()
        if raw_value == '':
            return None
        try:
            return int(raw_value)
        except ValueError:
            print(error_message)


def prompt_non_empty(prompt, error_message='Некорректный ввод, повторите: '):
    while True:
        value = input(prompt).strip()
        if value:
            return value
        print(error_message)


def prompt_text(prompt):
    return input(prompt).strip()


def prompt_pause(prompt=''):
    input(prompt)
