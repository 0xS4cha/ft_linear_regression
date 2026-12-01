RUN     := uv run python -m ft_linear_regression
CONFIG  := config/default.yaml
MODEL   := data/model.json

all: install

install:
	uv sync

train:
	$(RUN) train --config $(CONFIG)

predict:
	$(RUN) predict --config $(CONFIG)

evaluate:
	$(RUN) evaluate --config $(CONFIG)

gui:
	$(RUN) gui --config $(CONFIG)

clean:
	find . -type d -name __pycache__ -not -path './.venv/*' -exec rm -rf {} +

fclean: clean
	rm -f $(MODEL)
	rm -rf .venv

re: fclean all

.PHONY: all install train predict evaluate gui clean fclean re
