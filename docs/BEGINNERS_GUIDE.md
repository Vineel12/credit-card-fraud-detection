# 📚 Complete Beginner's Guide to Our Fraud Detection Project

## 🎯 What We Built and Why

Imagine you're a bank that processes thousands of credit card transactions every second. You need to instantly decide: "Is this transaction legitimate or fraudulent?" This project creates an intelligent system that can make this decision automatically using artificial intelligence.

## 🔄 The Transformation Journey

### Before: The Problem
We started with a **single massive Jupyter notebook** (12,660+ lines of code) that was like having all your work in one giant Microsoft Word document. Here's why this was problematic:

**Think of it like this**: Imagine trying to cook a 5-course meal using only one giant pot, with all ingredients mixed together, and only one person can cook at a time. That's what our original notebook was like!

### After: The Solution
We transformed it into a **modular, production-ready system** - like having a professional kitchen with specialized stations, multiple chefs working together, and proper organization.

## 🏗️ Architecture Explained (In Simple Terms)

### What is an API?
**API (Application Programming Interface)** is like a waiter in a restaurant:
- You (the customer) make a request: "I want to check if this transaction is fraud"
- The waiter (API) takes your request to the kitchen (our AI model)
- The kitchen (AI) prepares your answer: "Yes, it's fraud" or "No, it's legitimate"
- The waiter brings back the answer

### Why FastAPI?
We chose **FastAPI** as our waiter system because:

```python
# FastAPI makes it super easy to create APIs
from fastapi import FastAPI

app = FastAPI()


@router.post("/predict")
def predict_fraud(transaction: TransactionData):
    # FastAPI has already checked the order: all 30 fields present, numbers, Amount >= 0
    result = detector.predict(pd.DataFrame([transaction.model_dump()]))
    return {"is_fraud": bool(result["predictions"][0]), ...}
```

**Why FastAPI vs other options:**
- **vs Flask**: FastAPI is faster and has built-in documentation
- **vs Django**: Django is for websites, FastAPI is for APIs
- **vs Express.js**: We're using Python, Express is JavaScript

**Simple analogy**: If Flask is a bicycle and Django is a car, FastAPI is a motorcycle - fast, efficient, and perfect for our job.

## 🤖 The AI Brain: Machine Learning Explained

### What is Machine Learning?
Imagine teaching a child to recognize cats vs dogs:
1. Show them 1000 pictures labeled "cat" or "dog"
2. They learn patterns: cats have pointy ears, dogs bark, etc.
3. Now show them a new picture - they can guess if it's a cat or dog

Our AI does the same with transactions:
1. We show it 284,807 transactions labeled "fraud" or "legitimate"
2. It learns patterns. For example, a quarter of frauds are tiny "test" charges of about $1, and some combinations of the anonymised features (`V14`, `V4`, ...) almost only occur in fraud
3. When a new transaction comes, it predicts a fraud probability; above a threshold, we flag it

### Why XGBoost?
**XGBoost** is our AI "brain". Think of it like this:

```
One decision tree:  one simple flowchart ("is V14 < -5? is Amount < 2? ...")
XGBoost:            512 small flowcharts, each built to fix the mistakes of the ones before it.
                    Their scores are added up into one fraud score.
```

**Why XGBoost vs other options:**
- **vs Linear Regression**: Too simple, like using a ruler to measure a mountain
- **vs Neural Networks**: Like using a rocket to go to the grocery store (overkill)
- **vs Random Forest**: Also many trees, but built independently and averaged. Boosting is often more accurate on tabular data (not benchmarked here yet: plan item 2.7)
- **vs SVM**: Works well but slower and harder to explain

**Simple explanation**: imagine a first fraud analyst writes rough rules. A second analyst looks only at the cases the first got wrong and adds corrections. A third corrects the second, and so on, 512 times. Adding up everyone's corrections gives a very accurate score.

### What is SHAP?
**SHAP** is like having the AI explain its reasoning:

```
AI:   "This is fraud (probability 0.995)"
You:  "Why?"
SHAP: "V14 = -9  pushed the score up a lot
       V4  =  6  pushed it up
       V12 = -8  pushed it up a bit ..."
```

Try `/api/v1/explain` to see the real numbers. The contributions add up exactly to the model's score. This lets an analyst see *why* a transaction was flagged. In this dataset the features are anonymised (`V1`–`V28`), so the explanations make sense to analysts with access to the original data, not to customers.

## 🐳 Docker: Packaging Our Application

### What is Docker?
Imagine you wrote a recipe that works perfectly in your kitchen, but when friends try it in their kitchen, it fails because they have different ingredients, tools, or oven types.

**Docker** solves this by creating a "universal kitchen" that works exactly the same everywhere:

```dockerfile
# Simplified from our Dockerfile - a recipe that includes the kitchen too!
FROM python:3.13-slim                              # start with a basic kitchen
COPY requirements.txt .                            # bring the ingredient list
RUN pip install -r requirements.txt                # install the ingredients
COPY . .                                           # bring the recipe (code + trained model)
USER fraudapi                                      # don't cook as the restaurant owner (root)
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]   # start cooking
```

**Why Docker vs other options:**
- **vs Virtual Machines**: VMs are like shipping an entire house, Docker ships just the room you need
- **vs Manual Installation**: Like giving someone ingredients vs a complete meal kit
- **vs Conda**: Conda manages Python, Docker manages everything

## ☁️ Cloud Deployment: AWS ECS

### What is Cloud Computing?
Instead of buying and maintaining your own computers, you rent them from companies like Amazon (AWS), Microsoft (Azure), or Google (GCP).

**Think of it like this:**
- **Your own server**: Buying a car, paying for insurance, maintenance, parking
- **Cloud computing**: Using Uber - pay only when you use it, no maintenance

### Why AWS ECS?
**ECS (Elastic Container Service)** is like having a smart assistant that manages your Docker containers:

```
You: "I need to run my app"
ECS: "I'll start 2 copies in two different data centres"
You: "More people are using it, it's getting slow"
ECS: "CPU is above 60%, I'll start more copies (up to 6)"
You: "Traffic is low now"
ECS: "I'll shut down the extra copies to save money"
```

**Why ECS vs other options:**
- **vs EC2**: EC2 is like renting raw computers, ECS manages them for you
- **vs Lambda**: Lambda is for tiny tasks, our app needs to stay running
- **vs Kubernetes**: Kubernetes is more powerful but much more complex
- **vs Heroku**: Heroku is easier but more expensive and less flexible

## 🔒 Security: Protecting Our System

### Authentication (Who Are You?)
Like checking ID at a club entrance:

```python
# src/api/dependencies.py (simplified)
def require_api_key(api_key=Security(APIKeyHeader(name="X-API-Key")), config=Depends(get_config)):
    if not config.enable_auth:
        return  # no bouncer tonight
    if not api_key:
        raise HTTPException(401, "API key required")  # no ID
    if not hmac.compare_digest(api_key, config.api_key):  # constant-time comparison,
        raise HTTPException(401, "Invalid API key")  # so timing can't leak the key
```

The real key lives in AWS Secrets Manager (or your `.env`), never in the code, and the app refuses to start with a placeholder key.

### Rate Limiting (Don't Abuse Our Service)
Like a restaurant saying "maximum 2 drinks per person per hour":

```python
# Every client (API key, or IP address) gets a budget per minute
@router.post("/predict", dependencies=[Depends(predict_rate_limit)])   # 100/minute by default
def predict_fraud(...): ...
```

Go over the budget and you get HTTP `429 Too Many Requests` with a `Retry-After` header saying when to come back.

**Why these security measures:**
- **Prevents abuse**: Stops people from overwhelming our system
- **Protects data**: Ensures only authorized users access our AI
- **Compliance**: Banks have strict security requirements

## 📊 Monitoring: Keeping an Eye on Everything

### What is Prometheus?
**Prometheus** is like having security cameras and sensors throughout a building:

```python
# Count every scored transaction, labelled fraud or legit
prediction_counter.labels(prediction_type="single", result="fraud").inc()

# Record how long scoring took
prediction_histogram.labels(prediction_type="single").observe(duration)
```

Prometheus collects these every 15 seconds, Grafana draws them on a dashboard, and alert rules fire when something looks wrong, for example when more than 5% of requests fail or the incoming data drifts away from the training data.

**Why monitoring is crucial:**
- **Performance**: Is our system fast enough?
- **Errors**: Are things breaking?
- **Usage**: How many people are using our service?
- **Business metrics**: How much fraud are we catching?

### Health Checks
Like a nurse checking your vital signs:

```
GET /health/        -> 200 {"status": "healthy", ...}             "I'm alive"
GET /health/ready   -> 200 {"ready": true, "model_version": ...}   "I can do my job"
                    -> 503 {"ready": false, ...}                   "Don't send me patients yet - no model loaded"
```

The load balancer only sends traffic to copies that answer "ready".

## 🧪 Testing: Making Sure Everything Works

### Why Testing is Important
Imagine building a bridge without testing if it can hold weight - disaster waiting to happen!

A real test from `tests/api/test_routes.py`:
```python
def test_predict_flags_obvious_fraud(client, sample_transaction):
    """The synthetic model learned that high V1 + low V2 means fraud."""
    sample_transaction.update(V1=4.0, V2=-4.0)
    assert client.post("/api/v1/predict", json=sample_transaction).json()["is_fraud"] is True
```

**How the 120+ tests work:**
1. **A tiny practice kitchen:** a small model is trained in about a second on made-up data, so tests don't need the 150 MB dataset.
2. **Unit tests** check single pieces: metrics, the threshold choice, saving and loading, drift maths.
3. **API tests** start the real app and send real HTTP requests: valid and invalid input, authentication, rate limits, error handling.
4. **Config tests** check that every alert rule and dashboard chart uses a metric the app actually produces.

`python tasks.py check` runs them all, plus style and type checks. GitHub Actions runs the same thing on every push.

## 📁 Project Structure: Organization Matters

### Before (Messy)
```
Everything in one notebook
- Data loading
- Model training  
- API creation
- Configuration
- Tests
- Documentation
All mixed together in 12,660+ lines!
```

### After (Organized)
```
V2/
├── src/api/          # Restaurant front-of-house (endpoints, security, logging)
├── src/models/       # Kitchen (training, predicting, explaining)
├── src/monitoring/   # Taste-testing the ingredients (data drift)
├── src/utils/        # Kitchen tools (settings, logging)
├── src/train.py      # The training recipe: python -m src.train
├── deployment/       # Instructions for opening new restaurants (monitoring, AWS)
├── tests/            # Quality control
├── docs/             # Instruction manuals
├── data/             # Raw ingredients (not in git)
└── models/           # The trained model (not in git; recreate with the recipe)
```

**Why this structure:**
- **Separation of concerns**: Each folder has one job
- **Easy to find things**: Like organized kitchen vs messy one
- **Team collaboration**: Multiple people can work on different parts
- **Maintainability**: Easy to fix or upgrade parts

## 🔧 Configuration Management

### What is Configuration?
Like settings on your phone - same app, different preferences:

```dotenv
# .env for development
LOG_FORMAT=text
LOG_LEVEL=DEBUG
ENABLE_AUTH=false

# Production
LOG_FORMAT=json
LOG_LEVEL=INFO
ENABLE_AUTH=true
API_KEY=<from a secret store>
```

### Why Environment Variables?
Instead of hardcoding settings, we use environment variables:

```python
# Bad (hardcoded)
API_KEY = "super-secret-123"


# Good (configurable, validated, and hidden when printed)
class Config(BaseSettings):
    api_key: SecretStr = SecretStr("")  # read from the API_KEY environment variable
```

All settings are listed in [CONFIGURATION.md](CONFIGURATION.md).

**Benefits:**
- **Security**: Passwords not in code
- **Flexibility**: Same code, different environments
- **Compliance**: Easier to manage secrets

## 🚀 Why This Architecture vs Alternatives

### Monolithic vs Microservices
**We chose a modular monolith:**

```
Modular monolith (what we have):
[API + ML model in one process]  +  separate monitoring (Prometheus, Grafana)

Pure microservices:
[API service] + [ML service] + [Auth service] + ...
```

**Why monolithic for our case:**
- **Simpler deployment**: One thing to manage
- **Lower latency**: No network calls between services  
- **Easier debugging**: All logs in one place
- **Cost effective**: Fewer servers needed

### Synchronous predictions
Each prediction is computed while the caller waits, because that's what a payment flow needs: an answer before the transaction completes. The prediction routes are plain Python functions, so FastAPI runs them in a thread pool and one slow request doesn't block the others.

```python
@router.post("/predict")
def predict_fraud(transaction: TransactionData, ...):
    result = detector.predict(pd.DataFrame([transaction.model_dump()]))
    ...
```

Training is **not** an API endpoint. It's a separate command (`python -m src.train`) that produces a new model version you can review before switching to it. Retraining automatically inside the API would mean an untested model could start making decisions.

### Storage
There is no database. The model is a file (`models/model_v2.3.json`), and every prediction is appended to an audit log file (`logs/audit.jsonl`, one JSON object per line). A database becomes worthwhile once you need to query past predictions or store analyst feedback for retraining.

## 📈 Performance Considerations

### What we measured
Measured on a laptop running the Docker container (one worker, sequential requests):

| Request | Typical time |
|---|---|
| One prediction | about 7 ms |
| One prediction + SHAP explanation | about 12 ms |
| A batch of 1000 transactions | about 45 ms, roughly 22,000 per second |

A real payment system usually wants a decision well under 100 ms, so there is plenty of headroom.

**Why accuracy is the wrong number:** only 0.17% of transactions are fraud, so a "model" that always answers "not fraud" is 99.83% accurate and completely useless. We use **precision** (of the transactions we flag, how many really are fraud?) and **recall** (of all frauds, how many did we catch?).

### Load the model once
```python
# At startup (in the app's lifespan), not on every request
detector.load_model()
```
Loading takes a fraction of a second; doing it per request would multiply the latency.

### Scaling
Each container runs one worker. To handle more traffic, run more containers behind a load balancer. The AWS setup scales automatically between 2 and 6 containers based on CPU:

```hcl
# deployment/aws/terraform/ecs.tf
min_capacity = 2
max_capacity = 6
target_value = 60   # add containers when average CPU is above 60%
```

## 🔍 Why These Technology Choices

### Python vs Other Languages
**Why Python:**
- **Rich ML ecosystem**: scikit-learn, pandas, numpy
- **Easy to read**: Code looks like English
- **Fast development**: Get things done quickly
- **Large community**: Easy to find help

**Alternatives considered:**
- **Java**: Faster but more verbose, harder to develop
- **Go**: Very fast but smaller ML ecosystem  
- **JavaScript**: Good for web, weak for ML
- **R**: Great for statistics, poor for production APIs

### XGBoost vs Deep Learning
**Why XGBoost for fraud detection:**
- **Tabular data**: Our data is rows/columns, not images/text
- **Interpretability**: We can explain decisions (required for banks)
- **Training speed**: Minutes vs hours for deep learning
- **Data efficiency**: Works well with our dataset size

**When we'd use Deep Learning:**
- **Image analysis**: Detecting fraud in check images
- **Text analysis**: Analyzing transaction descriptions
- **Sequential data**: Time-series fraud patterns

### REST API vs GraphQL vs gRPC
**Why REST API:**
- **Simplicity**: Easy to understand and test
- **Caching**: HTTP caching works out of the box
- **Tooling**: Excellent tools and documentation
- **Standard**: Most systems understand REST

**Alternatives:**
- **GraphQL**: Better for complex queries, overkill for our use case
- **gRPC**: Faster but more complex, mainly for service-to-service

## 🎯 Business Value Explained

What the model does on the 55,133 test transactions it never saw during training:

```
94 frauds      -> 73 caught, 21 missed
55,039 normal  -> 55,031 passed, 8 wrongly flagged
```

- **Precision 90%:** when it flags something, it's fraud 9 times out of 10, so reviewers don't waste much time.
- **Recall 78%:** it catches a bit more than 3 out of 4 frauds.
- **Calibrated:** a transaction scored at 0.9 really is fraud about 90% of the time, so the number itself is meaningful.
- **The threshold is a business decision.** Lowering it catches more fraud but flags more legitimate customers. If you know what a missed fraud and a false alarm each cost, the training command can pick the threshold that minimises total cost (`--threshold-strategy cost`).

These numbers come from 2 days of anonymised European card data. Results on another bank's data would differ.

## 🔮 Future Enhancements (What's Next)

### Real-time Streaming
Currently: Batch processing
Future: Stream processing with Apache Kafka

```
Current: [Transaction] → [API] → [Response]
Future: [Stream] → [Real-time ML] → [Instant Action]
```

### Advanced ML Models
```
Current: XGBoost (great for current needs)
Future Options:
- Neural networks for complex patterns
- Ensemble models combining multiple approaches
- AutoML for automatic optimization
```

### A/B Testing Framework
```
Current: One model for everyone
Future: Test different models simultaneously
- 50% users get Model A
- 50% users get Model B  
- Compare performance, choose winner
```

## 📚 Learning Resources

### For Complete Beginners
1. **Python Basics**: [Python.org tutorial](https://docs.python.org/3/tutorial/)
2. **Machine Learning**: [Coursera ML Course](https://www.coursera.org/learn/machine-learning)
3. **APIs**: [FastAPI tutorial](https://fastapi.tiangolo.com/tutorial/)

### For Intermediate Developers
1. **Docker**: [Docker Getting Started](https://docs.docker.com/get-started/)
2. **Cloud Computing**: [AWS Fundamentals](https://aws.amazon.com/getting-started/)
3. **System Design**: [High Scalability](http://highscalability.com/)

### For Advanced Users
1. **ML in Production**: [MLOps Best Practices](https://ml-ops.org/)
2. **Microservices**: [Martin Fowler's Microservices](https://martinfowler.com/articles/microservices.html)
3. **Performance**: [High Performance Python](https://www.oreilly.com/library/view/high-performance-python/9781449361747/)

## 🤔 Common Questions Answered

### Q: Why not use a pre-built fraud detection service?
**A:** Pre-built services are like buying a suit off the rack - it might fit, but custom tailoring (our approach) fits perfectly and gives you control.

### Q: Isn't this over-engineered for a simple ML model?
**A:** Today it's simple, tomorrow it needs to handle millions of transactions. We built for where we're going, not where we are.

### Q: Why so much focus on monitoring and logging?
**A:** In production, when things break at 3 AM, good monitoring is the difference between 5-minute fixes and 5-hour outages.

### Q: Could we have used simpler tools?
**A:** Yes, but simple tools create complex problems later. We chose tools that grow with us.

## 🎉 What Was Achieved

1. **Restructured:** a single 12,660-line notebook became a tested Python package (`src/`) with an API, a training command and a deployment setup.
2. **A better model:** precision went from 24% to 90–95% at similar or better recall, after fixing how training decided when to stop. XGBoost then beat four other model types in cross-validation, and its probabilities were calibrated.
3. **Tested:** 120+ automated tests that run in about 10 seconds without needing the dataset.
4. **Observable:** metrics, alerts, a dashboard, data-drift detection, and an audit log of every decision.
5. **Deployable:** a Docker image, a local monitoring stack, and Terraform for AWS.

Details of every change are in [IMPROVEMENT_PLAN.md](../IMPROVEMENT_PLAN.md).

---

## 🎯 Final Thoughts

The questions that guided the design:

1. **Is the model's quality measured honestly?** Test data is used once, and the threshold is chosen on separate validation data.
2. **Can we see what it's doing in production?** Logs, metrics, drift and audit.
3. **Can someone else run it?** One command to train, one to serve, one to check everything.
4. **Is it safe to expose?** API keys, rate limits, no secrets in logs or responses.

It is a solid, well-tested foundation, not a finished banking product. The [model card](MODEL_CARD.md#limitations) lists what would still be needed.
