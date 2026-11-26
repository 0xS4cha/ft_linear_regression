PYTHON  := uv run python
CONFIG  := config/default.yaml
MODEL   := data/model.json

all: install

install:
	uv sync

train:
	$(PYTHON) -m src train --config $(CONFIG)

predict:
	$(PYTHON) -m src predict --config $(CONFIG)

gui:
	$(PYTHON) -m src gui --config $(CONFIG)

clean:
	find . -type d -name __pycache__ -not -path './.venv/*' -exec rm -rf {} +

fclean: clean
	rm -f $(MODEL)
	rm -rf .venv

re: fclean all

.PHONY: all install train predict gui clean fclean re
