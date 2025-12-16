from pyspark.sql import SparkSession
from pyspark.sql.functions import col, explode
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator

class RecommendationEngine:
    def __init__(self):
        print("Initializing Spark Session...")
        self.spark = SparkSession.builder \
            .appName("Module4-Recommendations") \
            .config("spark.hadoop.fs.defaultFS", "hdfs://namenode:9000") \
            .config("spark.jars", "/spark/jars/postgresql-42.2.23.jar") \
            .getOrCreate()
        
        # PostgreSQL connection properties
        self.postgres_url = "jdbc:postgresql://postgres-results:5432/movie_analytics"
        self.postgres_properties = {
            "user": "movieadmin",
            "password": "analytics2024",
            "driver": "org.postgresql.Driver"
        }
    
    def load_data(self):
        """Load ratings data from HDFS"""
        print("\n" + "=" * 60)
        print("Loading Data from HDFS...")
        print("=" * 60)
        
        # Load ratings
        self.ratings_df = self.spark.read.csv(
            "hdfs://namenode:9000/movie-data/raw/ratings.csv",
            header=True,
            inferSchema=True
        )
        
        # Load movies for movie titles
        self.movies_df = self.spark.read.csv(
            "hdfs://namenode:9000/movie-data/raw/movies.csv",
            header=True,
            inferSchema=True
        )
        
        print(f"✓ Ratings loaded: {self.ratings_df.count():,}")
        print(f"✓ Movies loaded: {self.movies_df.count():,}")
        
        print("\nSample ratings:")
        self.ratings_df.show(5)
    
    def prepare_training_data(self):
        """Prepare and split data for training"""
        print("\n" + "=" * 60)
        print("Preparing Training Data...")
        print("=" * 60)
        
        # For faster processing, we'll use a sample of users
        # In production, you'd use all data
        print("\nSampling data for efficient processing...")
        
        # Get users with at least 50 ratings (more selective)
        active_users = self.ratings_df.groupBy("userId").count() \
            .filter(col("count") >= 50) \
            .select("userId") \
            .limit(10000)  # Limit to 10,000 users for memory efficiency
        
        # Filter ratings to only active users
        filtered_ratings = self.ratings_df.join(active_users, "userId", "inner")
        
        user_count = active_users.count()
        rating_count = filtered_ratings.count()
        
        print(f"✓ Using {user_count:,} active users")
        print(f"✓ Training on {rating_count:,} ratings")
        
        # Split into training and test sets (80/20)
        train_data, test_data = filtered_ratings.randomSplit([0.8, 0.2], seed=42)
        
        train_count = train_data.count()
        test_count = test_data.count()
        
        print(f"✓ Training set: {train_count:,} ratings")
        print(f"✓ Test set: {test_count:,} ratings")
        
        return train_data, test_data, filtered_ratings
    
    def train_als_model(self, train_data, test_data):
        """Train ALS recommendation model"""
        print("\n" + "=" * 60)
        print("Training ALS Model...")
        print("=" * 60)
        
        # Configure ALS
        als = ALS(
            maxIter=10,
            regParam=0.1,
            userCol="userId",
            itemCol="movieId",
            ratingCol="rating",
            coldStartStrategy="drop",
            nonnegative=True
        )
        
        print("Training model (this may take 5-10 minutes)...")
        model = als.fit(train_data)
        
        print("✓ Model trained successfully!")
        
        # Evaluate model on test data
        print("\nEvaluating model on test set...")
        predictions = model.transform(test_data)
        
        evaluator = RegressionEvaluator(
            metricName="rmse",
            labelCol="rating",
            predictionCol="prediction"
        )
        
        rmse = evaluator.evaluate(predictions)
        print(f"✓ Root Mean Square Error (RMSE): {rmse:.4f}")
        
        # Calculate MAE as well
        evaluator_mae = RegressionEvaluator(
            metricName="mae",
            labelCol="rating",
            predictionCol="prediction"
        )
        mae = evaluator_mae.evaluate(predictions)
        print(f"✓ Mean Absolute Error (MAE): {mae:.4f}")
        
        return model
    
    def generate_recommendations(self, model, filtered_ratings):
        """Generate top 10 recommendations for each user"""
        print("\n" + "=" * 60)
        print("Generating Recommendations...")
        print("=" * 60)
        
        # Get unique users
        users = filtered_ratings.select("userId").distinct()
        user_count = users.count()
        
        print(f"Generating recommendations for {user_count:,} users...")
        
        # Generate top 10 movie recommendations for each user
        user_recs = model.recommendForAllUsers(10)
        
        print("✓ Recommendations generated!")
        
        # Explode recommendations array into rows
        user_recs_exploded = user_recs.select(
            col("userId"),
            explode(col("recommendations")).alias("recommendation")
        ).select(
            col("userId"),
            col("recommendation.movieId").alias("movieId"),
            col("recommendation.rating").alias("predicted_rating")
        )
        
        # Add movie titles
        recommendations_with_titles = user_recs_exploded.join(
            self.movies_df.select("movieId", col("title").alias("movie_title")),
            "movieId",
            "left"
        )
        
        # Add rank (1-10)
        from pyspark.sql.window import Window
        from pyspark.sql.functions import row_number
        
        window_spec = Window.partitionBy("userId").orderBy(col("predicted_rating").desc())
        
        recommendations_final = recommendations_with_titles.withColumn(
            "rank",
            row_number().over(window_spec)
        )
        
        print(f"✓ Generated {recommendations_final.count():,} recommendations")
        
        return recommendations_final
    
    def show_sample_recommendations(self, recommendations_df):
        """Display sample recommendations"""
        print("\n" + "=" * 60)
        print("SAMPLE RECOMMENDATIONS")
        print("=" * 60)
        
        # Show recommendations for 3 random users
        sample_users = recommendations_df.select("userId").distinct().limit(3).collect()
        
        for user_row in sample_users:
            user_id = user_row["userId"]
            print(f"\nTop 10 recommendations for User {user_id}:")
            print("-" * 60)
            
            user_recs = recommendations_df.filter(col("userId") == user_id) \
                .orderBy("rank") \
                .select("rank", "movie_title", col("predicted_rating").cast("decimal(3,2)"))
            
            user_recs.show(10, truncate=False)
    
    def save_to_hdfs(self, recommendations_df):
        """Save recommendations to HDFS"""
        print("\n" + "=" * 60)
        print("Saving Results to HDFS...")
        print("=" * 60)
        
        output_path = "hdfs://namenode:9000/movie-data/processed/recommendations"
        
        # Select columns for saving
        results_df = recommendations_df.select(
            "userId",
            "movieId",
            "movie_title",
            "predicted_rating",
            "rank"
        )
        
        results_df.write.mode("overwrite").csv(
            output_path,
            header=True
        )
        
        print(f"✓ Results saved to HDFS: {output_path}")
    
    def save_to_postgres(self, recommendations_df):
        """Save recommendations to PostgreSQL"""
        print("\n" + "=" * 60)
        print("Saving Results to PostgreSQL...")
        print("=" * 60)
        
        try:
            # Prepare data for PostgreSQL
            results_df = recommendations_df.select(
                col("userId").cast("integer").alias("user_id"),
                col("movieId").cast("integer").alias("movie_id"),
                col("predicted_rating").cast("decimal(3,2)"),
                col("rank").cast("integer")
            )
            
            # Add algorithm column
            from pyspark.sql.functions import lit
            results_df = results_df.withColumn("algorithm", lit("als"))
            
            results_df.write.jdbc(
                url=self.postgres_url,
                table="recommendations",
                mode="overwrite",
                properties=self.postgres_properties
            )
            print("✓ Results saved to PostgreSQL!")
        except Exception as e:
            print(f"✗ Error saving to PostgreSQL: {e}")
            print("Results are still saved to HDFS")
    
    def run(self):
        """Execute the complete pipeline"""
        print("\n" + "=" * 60)
        print("MODULE 4: RECOMMENDATION ENGINE")
        print("=" * 60)
        
        try:
            # Step 1: Load data
            self.load_data()
            
            # Step 2: Prepare training data
            train_data, test_data, filtered_ratings = self.prepare_training_data()
            
            # Step 3: Train ALS model
            model = self.train_als_model(train_data, test_data)
            
            # Step 4: Generate recommendations
            recommendations_df = self.generate_recommendations(model, filtered_ratings)
            
            # Step 5: Show sample recommendations
            self.show_sample_recommendations(recommendations_df)
            
            # Step 6: Save to HDFS
            self.save_to_hdfs(recommendations_df)
            
            # Step 7: Save to PostgreSQL
            self.save_to_postgres(recommendations_df)
            
            print("\n" + "=" * 60)
            print("✓ MODULE 4 COMPLETE!")
            print("=" * 60)
            print("\nAll 4 analytics modules are now complete!")
            print("You can query results from PostgreSQL or build a web interface.")
            
        except Exception as e:
            print(f"\n✗ Error: {e}")
            import traceback
            traceback.print_exc()
        
        finally:
            self.spark.stop()

if __name__ == "__main__":
    module = RecommendationEngine()
    module.run()