To build the Docker: 

```
docker build \
  -t tblite-manual \
  OpenThoughts-TBLite/broken-python/environment
```

Run the Docker: 

```
docker run -d \
  --name tblite-manual \
  --entrypoint /bin/sh \
  tblite-manual \
  -c 'while :; do sleep 3600; done'
```

Check it's running: 
```
docker ps
```

Interact with it: 
```
docker exec tblite-manual bash -lc "python --version"
docker exec tblite-manual bash -lc "python -m pip --version"
```

The second command should fail, as pip is not installed. 

Clean it up: 
```
docker rm -f tblite-manual
```

Create a clean venv: 
```
uv python install 3.12
uv venv --python 3.12 --seed
```

When creating a tmux, to ensure Docker runs inside it: 
```
newgrp docker
```
Then the tmux will have Docker working. 

Performance (as documented by OpenAI):

Model	TBLite	Terminal-Bench 2.0
Kimi K2.5	75.1%	35.2%
GLM-4.7	67.7%	35.2%
Claude Haiku 4.5	64.4%	28.3%
GPT-5 mini	50.5%	24.9%
Qwen3-Coder 480B	42.1%	26.6%
Qwen3-235B	37.0%	14.6%
Nemotron-3-Nano 30B	21.5%	9.5%