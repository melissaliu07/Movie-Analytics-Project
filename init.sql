-- Database schema for Movie Analytics System

-- Module 1: Rating Statistics Results
CREATE TABLE rating_statistics (
    movie_id INTEGER PRIMARY KEY,
    movie_title VARCHAR(500),
    avg_rating DECIMAL(3,2),
    median_rating DECIMAL(3,2),
    std_dev DECIMAL(3,2),
    rating_count INTEGER,
    genres VARCHAR(200),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_rating_stats_avg ON rating_statistics(avg_rating DESC);
CREATE INDEX idx_rating_stats_count ON rating_statistics(rating_count DESC);

-- Module 2: Temporal Analysis Results
CREATE TABLE temporal_analysis (
    movie_id INTEGER PRIMARY KEY,
    movie_title VARCHAR(500),
    release_date DATE,
    week1_avg DECIMAL(3,2),
    month1_avg DECIMAL(3,2),
    year1_avg DECIMAL(3,2),
    rating_stability DECIMAL(3,2),
    rating_trend VARCHAR(50),
    pattern_type VARCHAR(50), -- 'sleeper_hit', 'hype_failure', 'stable', 'declining'
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_temporal_pattern ON temporal_analysis(pattern_type);
CREATE INDEX idx_temporal_trend ON temporal_analysis(rating_trend);

-- Module 3: User Segmentation Results
CREATE TABLE user_clusters (
    user_id INTEGER PRIMARY KEY,
    cluster_id INTEGER,
    cluster_label VARCHAR(50), -- 'generous_rater', 'harsh_critic', 'balanced', 'casual', 'super_user'
    avg_rating_given DECIMAL(3,2),
    rating_count INTEGER,
    rating_variance DECIMAL(3,2),
    preferred_genres VARCHAR(200),
    activity_level VARCHAR(20),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_cluster_label ON user_clusters(cluster_label);
CREATE INDEX idx_cluster_id ON user_clusters(cluster_id);

-- Module 4: Recommendations
CREATE TABLE recommendations (
    user_id INTEGER,
    movie_id INTEGER,
    predicted_rating DECIMAL(3,2),
    rank INTEGER,
    algorithm VARCHAR(50), -- 'als', 'content_based', 'hybrid'
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (user_id, movie_id, algorithm)
);

CREATE INDEX idx_recommendations_user ON recommendations(user_id, rank);
CREATE INDEX idx_recommendations_movie ON recommendations(movie_id);

-- Genre popularity tracking over time
CREATE TABLE genre_trends (
    genre VARCHAR(50),
    year INTEGER,
    avg_rating DECIMAL(3,2),
    movie_count INTEGER,
    total_ratings INTEGER,
    PRIMARY KEY (genre, year)
);

CREATE INDEX idx_genre_year ON genre_trends(year, avg_rating DESC);

-- Movie metadata (supplementary table)
CREATE TABLE movies_metadata (
    movie_id INTEGER PRIMARY KEY,
    title VARCHAR(500),
    release_year INTEGER,
    genres VARCHAR(200),
    first_rating_date DATE,
    latest_rating_date DATE,
    data_loaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Performance monitoring table
CREATE TABLE processing_logs (
    log_id SERIAL PRIMARY KEY,
    module_name VARCHAR(50),
    status VARCHAR(20), -- 'started', 'completed', 'failed'
    records_processed INTEGER,
    execution_time_seconds INTEGER,
    error_message TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Grant permissions (for safety)
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO movieadmin;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO movieadmin;
```

**Save the file.**

---

### File 4: Create `.gitignore` (Optional but Recommended)

If you plan to use Git for version control, create a `.gitignore` file in the root:
```
# Data files
data/raw/*.csv
data/processed/*.csv

# Python
__pycache__/
*.py[cod]
*.so
.Python
venv/
env/

# Jupyter Notebooks
.ipynb_checkpoints/

# Docker
*.log

# IDE
.vscode/
.idea/

# OS
.DS_Store
Thumbs.db
```

**Save the file.**

---

## Step 4: Verify Your Files

Your project structure should now look like this:
```
movie-analytics/
├── docker-compose.yml    ← NEW
├── hadoop.env            ← NEW
├── init.sql              ← NEW
├── .gitignore            ← NEW (optional)
├── docker/
├── data/
│   └── raw/
├── notebooks/
└── src/
    ├── api/
    └── modules/