Cairo University – Faculty of Engineering – Computer Department Advanced Database Systems 

# **Building a Semantic Search Engine with Vectorized Databases** 

Complete Project Specification 

## **1. Project Overview** 

Semantic search finds results by meaning rather than by matching keywords. Text (or an image) is converted by an AI model into a vector called an embedding, and two pieces of content with similar meaning have embeddings that point in similar directions. Searching therefore becomes: given the embedding of a query, find the stored embeddings that are most similar to it. 

**Your task.** Design and implement an on-disk index for a vector column so that the **top-10 most similar vectors** to a query can be found quickly, using very little memory, and with high accuracy. Similarity is measured by cosine similarity. 

The difficulty is scale. The database has 20 million vectors. Comparing a query against every one of them (brute force) is exact but far too expensive, and the whole database does not fit in the memory you are allowed to use. You must build an index that lets a query examine only a small part of the data while still finding most of the true nearest neighbours. 

### **1.1 Why brute force is not an option** 

|**Quantity**|**Value**|
|---|---|
|Vectors in the database|20,000,000|
|Dimension of each vector|64 (float32, 256 bytes)|
|Size of the raw data|≈ 5.12 GB|
|Memory you are allowed during retrieval|200 MB (about 4% of the data)|
|Similarity computations per query (brute force)|20,000,000|



Brute force must read the whole 5 GB file and do 20 million similarity computations for every single query. Your index should reduce both numbers by orders of magnitude. 

### **1.2 Learning objectives** 

- Design disk-based index structures under a strict memory budget. 

Advanced Database Systems – Project Specification – Page 1 

- Understand and quantify the trade-off between accuracy (recall) and cost (I/O and computation). 

- Apply techniques such as clustering (inverted files), quantization/compression, and dimensionality reduction. 

- Reason about algorithms with cost models, as in a database systems course. 

## **2. The Data** 

The database contains real sentence embeddings, produced by an embedding model from English text. The queries are also embeddings of real English sentences. 

|**Item**|**Description**|
|---|---|
|Database size (ranked)|20,000,000 vectors|
|Vector dimension|64|
|Element type|float32 (4 bytes per number)|
|Bytes per stored vector|256|
|Vector ID|The row number in the file (starting at 0). There is no separate ID<br>column.|
|Similarity measure|Cosine similarity|
|Top-k|k = 10|
|Evaluation queries|500 English sentences, embedded with the same model. They are<br>NOT rows of the database.|



**Ties.** If two vectors have the same similarity to the query, the one with the lower ID is ranked higher. 

The database file is a flat binary file of float32 values in row-major order. Row i occupies bytes [i × 256, (i + 1) × 256). It can be read without loading the whole file using a memory-mapped array (the provided vec_db.py shows how). 

## **3. Rules and Restrictions** 

### **3.1 Language and libraries** 

- The whole project must be written in Python. 

- Allowed: NumPy, Pandas, SciPy, scikit-learn and standard Python packages. 

- **Not allowed:** specialised vector-search libraries such as FAISS, Annoy or HNSWlib, and any database management system (MySQL, PostgreSQL, etc.). 

Advanced Database Systems – Project Specification – Page 2 

### **3.2 No caching** 

The index must live on disk, and every query must read what it needs from disk by itself. Nothing may be kept in memory from one query to the next, and nothing may be loaded outside the class either. 

- **__init__()** must not read any file and must not store data in memory. Only simple values such as file paths (strings) and integers may be stored. Any other variable created in __init__() is considered a cache. 

- **Nothing outside the class** (module-level code, global variables, code that runs at import time) may load the database, the index, or any part of them either. Everything must be loaded from disk from inside a call to retrieve_one(). 

- **retrieve()** is provided and must not be changed. It must not read any file either: it only calls retrieve_one() for each query and adds up the counters. 

- **retrieve_one()** must not use any cache from anywhere. No instance variables, global variables, module-level variables, or decorators such as functools.lru_cache may carry data from one call to the next. Nothing may be saved on self between calls of retrieve_one(): look carefully at your own use of self, since it is the easiest place for an accidental cache to hide. 

- **Every read from disk happens inside retrieve_one(), for every query. Reading a chunk counts the whole chunk that you read, not only the part you use.** 

- This includes small files such as the file of cluster centroids: it must be read from disk again in every call of retrieve_one(), and those bytes are counted in bytes_read. 

- **Building the index** in _build_index() is separate. It may read the database and write index files, but it must not keep anything in memory for later queries. 

**Example of what is not allowed:** loading the cluster centroids into a NumPy array in __init__() or in retrieve() and reusing it for every query. **Required:** retrieve_one() reads the centroid file from disk each time it is called. 

### **3.3 Fixed interface** 

The class VecDB and its methods retrieve_one() and retrieve() must keep the names and parameter order shown below. You implement retrieve_one() and _build_index(), and you may add any other functions and files. The evaluator calls retrieve(). 

### **3.4 The tunable parameter must be meaningful** 

The second parameter of retrieve_one() and retrieve() (called skip in the brute-force reference) is your accuracy/cost knob. Whatever you name it and however you define it, it must have a real semantic meaning in your index, such as the number of clusters to probe, a search width, or a similar quantity that genuinely changes how much of the index is examined. A parameter that does not correspond to anything meaningful in your design (for example a value that is ignored, or only changes the answer in an arbitrary way) is not acceptable. 

Advanced Database Systems – Project Specification – Page 3 

### **3.5 Academic integrity** 

The counters your code returns are checked against your code by the teaching assistant. Returning counters that do not match what your code does, or copying another team's solution, is treated as plagiarism and is penalised severely. 

## **4. Code Interface** 

You are given a file vec_db.py containing a class VecDB with a working brute-force implementation. Replace the brute-force logic with your index. The important methods are: 

|**Method**|**Purpose**|
|---|---|
|__init__()|Creates the object. Stores only paths. Reads nothing and keeps no<br>data in memory. database_file_path is the path to the raw database<br>file; index_file_path is None by default (see below).|
|_build_index()|Empty in the template. Put your index-building code here. It writes<br>the index to disk.|
|get_one_row(i)|Reads one vector from disk without loading the whole file.|
|get_all_rows()|Loads the entire database into memory. Do not use this in retrieval.|
|insert_records()|Appends new rows and rebuilds the index. Optional: handling<br>insertions is not required.|
|retrieve_one(query, knob,<br>top_k=10)|Answers ONE query with your index. You implement this.|
|retrieve(queries, knob,<br>top_k=10)|Provided. Calls retrieve_one() for every query and adds up the<br>counters. Do not change it.|



**index_file_path defaults to None.** The evaluation machine only passes database_file_path (the path to the raw database), not index_file_path. Your code must not rely on receiving an index_file_path: choose your own index file name(s) when it is None. 

### **4.1 The search functions** 

```
def retrieve_one(self, query, skip, top_k=10):
    ...                      # your index: reads from disk, no cache
    return result, bytes_read, dist_bytes
def retrieve(self, queries, skip, top_k=10):
    ...                      # provided: loops over retrieve_one and sums
    return results, bytes_read, dist_bytes
```

Advanced Database Systems – Project Specification – Page 4 

|**Item**|**Meaning**|
|---|---|
|query / queries|One query vector of shape (64,), or an array of shape (Q, 64) for retrieve().|
|skip (second<br>parameter)|Your tunable parameter, the accuracy/cost knob. The name is up to you, but it<br>must be semantically meaningful.|
|top_k (third<br>parameter)|Number of neighbours to return per query. Default 10, which is the value used in<br>the evaluation.|
|result / results|The top_k row IDs of one query, best first; retrieve() returns a list of these, one<br>per query.|
|bytes_read|Total bytes read from the database and index files (for one query, or summed<br>over the batch).|
|dist_bytes|distance computations × bytes per vector compared (for one query, or summed<br>over the batch).|



The second parameter is your tunable parameter. It is called skip only in the brute-force reference. In your index you may give it any name and any meaning, as long as that meaning is real. It must be one non-negative integer, and the evaluator passes it by position, so it must stay the second parameter, and top_k=10 must stay the third. 

### **4.2 The reference brute-force solution** 

The provided vec_db.py is a complete, correct brute-force implementation that already returns the required outputs. Use it as a template for the interface and as a working example of the counting. With skip = 0 it reads every row. With skip = s it reads one row, skips s rows, and repeats, so it examines only every (s+1)-th row. A larger skip is cheaper and less accurate. Its behaviour on a random database: 

|**skip**|**Rows read**|**Recall@10**|**Cost (relative to skip = 0)**|
|---|---|---|---|
|0|100%|1.00 (exact)|1.00|
|1|50%|≈ 0.50|0.50|
|3|25%|≈ 0.25|0.25|
|15|6.25%|≈ 0.06|0.06|



Notice that the recall of the reference falls exactly as fast as its cost, because skipping rows blindly throws information away. A good index does much better: it decides which part of the data to examine, so it keeps high recall at a small fraction of the cost. 

Advanced Database Systems – Project Specification – Page 5 

## **5. The Cost Model** 

Speed on a shared machine is noisy. Instead of ranking by running time, your solution is ranked by a cost that counts the work done, which gives the same number on any machine. Cost has two parts: bytes read from disk, and distance computations. 

### **5.1 Definition** 

For one query: 

```
cost = bytes_read + C * dist_bytes / 256
dist_bytes = distance_computations * bytes_per_vector_compared
C          = 100   (fixed exchange rate between computation and bytes)
256        = bytes of one float32 vector of dimension 64
```

retrieve_one() returns bytes_read and dist_bytes for its query, and retrieve() adds them up over the queries. The evaluator computes the cost from these sums and divides by the number of queries (500) to get the **cost per query** . All scores in this document use cost per query. 

### **5.2 What to count** 

- **bytes_read:** every byte your code reads from the database file and from your index files during retrieval. This includes centroid files, inverted lists, codebooks, quantized vectors, raw vectors used for re-ranking, and any read from disk. Reading a chunk counts the whole chunk that you read, not only the part you use. 

- **distance_computations:** the number of times you compute a similarity (or distance) between the query and one stored item. Comparing the query with one centroid counts as one. Scoring one candidate vector counts as one. 

- **bytes_per_vector_compared:** the number of bytes of vector data actually used in one similarity computation. 

|**Type of comparison**|**Bytes**|**Counts as (units of 256)**|
|---|---|---|
|Full float32 vector, 64 dimensions|256|1|
|Full float64 vector, 64 dimensions|512|2|
|float32 vector reduced to 32 dimensions|128|0.5|
|Product-quantization code of M bytes|M|M / 256|



If you use several different comparison types in one query (for example centroid comparisons in float32 and candidate scoring on a reduced or quantized representation), add up distance_computations × bytes_per_vector_compared for each type. That sum is dist_bytes. 

Advanced Database Systems – Project Specification – Page 6 

### **5.3 The per-query counting rule** 

Costs are counted per query. retrieve_one() handles a single query and returns the counters of that query alone; retrieve() simply adds them up. Every query is therefore charged for everything it reads and computes, and no read can be shared between queries, because each call of retrieve_one() must read what it needs from disk by itself. A batch of Q queries that do the same work reports exactly Q times the counters of one query. The reference vec_db.py follows this rule. 

The rule makes all designs comparable. Without it, a solution that read its data once and reused it for the whole batch would look far cheaper than one that reads per query, even though they do the same work. 

**Plagiarism in counting is penalized heavily.** Reporting counters that are inconsistent with what your code actually does, whether by mistake or on purpose, is treated the same as any other academic integrity violation and costs a large amount of your grade, not only the score of the affected run. 

**Be careful with self in retrieve_one().** This is the most common place where an accidental cache appears. Before you submit, look closely at every place your code reads or writes an attribute of self inside retrieve_one(), and check that nothing computed in one call is silently reused in the next. 

### **5.4 Worked example: brute force** 

For the 20-million-row database, brute force reads the whole file for every query and compares every row. For 500 queries: 

`bytes_read = 20,000,000 * 256   = 5.12e9` <mark>`dist_bytes = 20,000,000 * 256   = 5.12e9`</mark> cost/query = 5.12e9 + 100 * 5.12e9 / 256 = 7.12e9   (for each of 500 queries) 

Brute force is therefore about 72% I/O and 28% computation. The value 7.12 × 10⁹ is used as the penalty in the scoring below. 

## **6. Scoring and Ranking** 

The competition is decided by one number, the score, computed on the 20-million-row database with 500 queries. **Lower is better.** Everything else in this document is either a pass/fail requirement or reported without being graded. 

### **6.1 Recall** 

For each query, recall@10 is the fraction of the true 10 nearest neighbours (by cosine similarity, computed exactly) that appear in your 10 results. Your recall for a run is the average over the 500 queries. 

Advanced Database Systems – Project Specification – Page 7 

### **6.2 The accuracy/cost sweep** 

Every index has a knob that trades accuracy for cost: examine more data and you find more of the true neighbours but pay more. You expose this knob through the second parameter of retrieve_one() and retrieve(). 

**You choose 7 values of the knob.** The evaluator runs the 500 queries once for each of your 7 values and measures, for each run, the recall and the cost per query. You therefore get 7 points (recall, cost). 

- The evaluator, not you, measures recall. The cost comes from the counters your code returns. 

- Choose your 7 values wisely: they should cover the range of recall targets below. 

### **6.3 Recall targets** 

The score is evaluated at seven fixed recall targets that you cannot influence: 

|||**Recall targets**|
|---|---|---|
|0.75|0.80|0.85      0.90      0.95      0.98      0.99|



### **6.4 The score** 

1. **For each target T,** find the cheapest run (lowest cost per query) among your 7 runs whose recall is at least T. 

2. **If none of your runs reaches T,** that target gets a fixed penalty cost of 7.12 × 10⁹ (the cost of brute force). 

3. **Take the logarithm** of that cost: v(T) is proportional to log10(cost per query). Cheaper is lower. 

4. **Your score** is the average of the 7 values v(T). 

**The lower the score, the better.** The exact scale of the score will be confirmed with the evaluation script; what matters for now is that it increases with log10(cost per query), so a design that is ten times cheaper always gets a noticeably lower score, and a target that is never reached always costs the maximum penalty. 

**Why this design is fair.** The recall targets are fixed by us, so the position of your points cannot be manipulated. There is no interpolation between points. A point can only help you at the targets it actually reaches. Putting all 7 values at very high recall does not help: each such point is expensive, and you would lose at the low targets, where a cheap point is what earns a low value. The penalty is the cost of brute force, so failing to reach a target is never better than doing no indexing at all. 

Advanced Database Systems – Project Specification – Page 8 

### **6.5 Worked example** 

A team submits these 7 runs (recall, cost per query): 

|**Run**|**Recall (cost)**|**Run**|**Recall (cost)**|
|---|---|---|---|
|1|0.72   (1.2e6)|5|0.96   (2.6e7)|
|2|0.78   (2.0e6)|6|0.985 (7.0e7)|
|3|0.86   (4.5e6)|7|0.97   (3.5e7)|
|4|0.93   (1.1e7)|||



|**Target**|**Cheapest run with recall ≥ target**|**Cost per query**|**v (10 * log10(cost))**|
|---|---|---|---|
|0.75|run 2 (0.78)|2.0e6|63.010|
|0.80|run 3 (0.86)|4.5e6|66.532|
|0.85|run 3 (0.86)|4.5e6|66.532|
|0.90|run 4 (0.93)|1.1e7|70.414|
|0.95|run 5 (0.96)|2.6e7|74.150|
|0.98|run 6 (0.985)|7.0e7|78.451|
|0.99|none reaches 0.99: penalty|7.12e9|98.525|



#### **Score = (63.010 + 66.532 + 66.532 + 70.414 + 74.150 + 78.451 + 98.525) / 7 = 73.945** 

Observe three things. Run 1 (recall 0.72) is below every target, so it earns nothing. Run 3 serves two targets at once, which is normal. And because no run reached 0.99, the last target cost this team a large penalty: reaching every target matters. 

## **7. Requirements (Pass / Fail)** 

These requirements must be satisfied. They are not part of the score. 

|**Requirement**|**Limit**|**Notes**|
|---|---|---|
|Peak memory during retrieval|200 MB|Measured by the evaluation script<br>(reported in KB).|
|Time per query|3 seconds|Each query must finish within 3 s.|
|Interface|Unchanged|retrieve_one() and retrieve() keep their<br>names and parameter order.|
|No caching|None allowed|Every query reads what it needs from<br>disk by itself.|



Advanced Database Systems – Project Specification – Page 9 

|**Requirement**|**Limit**|**Notes**|
|---|---|---|
|Libraries|Python only|No FAISS, Annoy, HNSWlib or database<br>management systems.|



**Violations.** A run that breaks the memory or time limit is invalid and is treated as if it had not been submitted (it can never help you at any target). Because you choose your 7 knob values, you can always avoid settings that violate a limit. 

**Playing with caching, counting or libraries hurts your grade heavily.** Disguising a cache, misreporting bytes_read or dist_bytes, or using a forbidden library are all academic integrity violations, not ordinary bugs. They are penalized far more severely than a low score, and can disqualify a solution from the ranking entirely. 

## **8. What You Must Report** 

### **8.1 Produced by the evaluation script** 

- Recall@10 for each of your 7 runs. 

- Peak memory during retrieval (KB), total retrieval time (ms), and index size on disk (MB). None of these three affects the ranking. 

- Your final score and the value at each target. 

- Index build time. 

- Peak memory used while building the index. 

Report the true values honestly. It don’t affect the grade. 

### **8.3 The counters** 

The bytes_read and dist_bytes values returned by your code are your reported counters. Also state in your design document your vector data type and bytes_per_vector_compared for each kind of comparison you perform. The teaching assistant checks them against your code. 

## **9. Deliverables and Timeline** 

### **9.1 Deliverables** 

- **Design document** (initial version in Week 7, final version in Week 12), meeting the requirements of Section 10. 

- **Code,** in a private GitHub repository. 

- **Index files** for the 20-million-row database, uploaded to Google Drive. 

The exact submission mechanics (what you fill in the submission form, how the repository access and the Drive upload are structured) will be given to you separately, together with the evaluation script. 

Advanced Database Systems – Project Specification – Page 10 

### **9.2 Timeline** 

|**When**|**What**|
|---|---|
|Week 7|Initial design document.|
|Week 10|Phase 0 (ungraded trial run). Submit your solution and receive results.|
|Week 12|Final submission: design document, code and index files. Final evaluation.|



### **9.3 Phase 0 (ungraded trial)** 

- Phase 0 is run by the TA on the same 20-million-row database and the same 500 queries as the final evaluation. 

- You are not given the queries. You receive only your own results (recall for each run, your cost and your score). 

- Phase 0 is not graded. Use it to check that your code runs, that your counters are sensible, and to tune your knob values. 

## **10. The Design Document** 

Your design document must explain your solution well enough for someone else to understand and reproduce it. It must be submitted as a **PDF** . It must **at least** contain: 

1. **Overview and architecture.** The steps of your solution, in order, and why each is suited to the requirements. 

2. **Data structures and file layout.** What is stored on disk, in which files, in which format. 

3. **Index building.** The steps, the number of computations they need and the memory they use. 

4. **Retrieval.** The steps for one query, and an estimate of the number of distance computations and bytes read. 

5. **The tunable parameter.** What your second parameter means in your index, and how it changes recall and cost. 

6. **Cost accounting.** Your vector data types, bytes per vector compared, and how you count bytes_read and distance_computations. 

7. **Experiments.** A table or graph of recall versus cost per query for your knob values, other algorithms or variants you tried and why you did or did not use them, and a discussion of the trade-offs and design choices. 

8. **Memory.** Why/How your retrieval respects the 200 MB limit. 


Advanced Database Systems – Project Specification – Page 11 

