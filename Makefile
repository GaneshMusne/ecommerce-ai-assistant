run-docker-compose:
	uv sync
	docker-compose up --build

stop-docker-compose:
	docker-compose down
