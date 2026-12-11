import yaml

def load_config() -> dict:
    try:
        with open("config.yaml", "r", encoding="utf-8") as config_file:
            return yaml.safe_load(config_file)

    except FileNotFoundError as e:
        raise FileNotFoundError("config.yaml not found") from e