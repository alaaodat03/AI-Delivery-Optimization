install:
	pip install -r requirements.txt

run:
	python run_pipeline.py

dashboard:
	streamlit run dashboard/app.py

test:
	pytest tests/ -v

docker-build:
	docker build -t ai-delivery .

docker-run:
	docker run -p 8501:8501 ai-delivery

clean:
	rm -rf __pycache__ .pytest_cache
