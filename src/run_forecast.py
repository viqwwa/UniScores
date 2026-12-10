import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from facade import ForecastFacade

if __name__ == "__main__":
    facade = ForecastFacade()
    results = facade.run_all(save=True)

    print("\n--- Итоговые метрики моделей ---")
    for name, res in results.items():
        print(f"{name}: {res['metrics']}")