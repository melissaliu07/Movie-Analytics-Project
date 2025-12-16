from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, avg, count, variance, collect_list, 
    concat_ws, expr, when, stddev
)
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator

class UserSegmentation:
    def __init__(self):
        print("Initializing Spark Session...")
        self.spark = SparkSession.builder \
            .appName("Module3-UserSegmentation") \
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
        """Load ratings and movies data from HDFS"""
        print("\n" + "=" * 60)
        print("Loading Data from HDFS...")
        print("=" * 60)
        
        # Load ratings
        self.ratings_df = self.spark.read.csv(
            "hdfs://namenode:9000/movie-data/raw/ratings.csv",
            header=True,
            inferSchema=True
        )
        
        # Load movies (for genre information)
        self.movies_df = self.spark.read.csv(
            "hdfs://namenode:9000/movie-data/raw/movies.csv",
            header=True,
            inferSchema=True
        )
        
        print(f"✓ Ratings loaded: {self.ratings_df.count():,}")
        print(f"✓ Movies loaded: {self.movies_df.count():,}")
        
        print("\nSample ratings:")
        self.ratings_df.show(5)
    
    def calculate_user_features(self):
        """Calculate features for each user"""
        print("\n" + "=" * 60)
        print("Calculating User Features...")
        print("=" * 60)
        
        # Calculate basic user statistics
        user_stats = self.ratings_df.groupBy("userId").agg(
            avg("rating").alias("avg_rating_given"),
            count("rating").alias("rating_count"),
            variance("rating").alias("rating_variance"),
            stddev("rating").alias("rating_stddev")
        )
        
        print(f"✓ Calculated statistics for {user_stats.count():,} users")
        
        # Join ratings with movies to get genres
        ratings_with_genres = self.ratings_df.join(
            self.movies_df.select("movieId", "genres"),
            "movieId"
        )
        
        # Find preferred genres for each user (most rated genres)
        user_genres = ratings_with_genres.groupBy("userId", "genres").agg(
            count("*").alias("genre_count")
        )
        
        # Get top genre per user
        from pyspark.sql.window import Window
        from pyspark.sql.functions import row_number
        
        window_spec = Window.partitionBy("userId").orderBy(col("genre_count").desc())
        
        top_genres = user_genres.withColumn(
            "rank",
            row_number().over(window_spec)
        ).filter(col("rank") == 1).select("userId", col("genres").alias("preferred_genres"))
        
        # Join all features together
        user_features = user_stats.join(top_genres, "userId", "left")
        
        # Fill null values
        user_features = user_features.fillna({
            "rating_variance": 0.0,
            "rating_stddev": 0.0,
            "preferred_genres": "Unknown"
        })
        
        # Classify activity level
        user_features = user_features.withColumn(
            "activity_level",
            when(col("rating_count") < 20, "casual")
            .when(col("rating_count") < 100, "regular")
            .when(col("rating_count") < 500, "active")
            .otherwise("super_user")
        )
        
        print("\nSample user features:")
        user_features.show(10, truncate=False)
        
        print("\nActivity level distribution:")
        user_features.groupBy("activity_level").count().orderBy("count", ascending=False).show()
        
        return user_features
    
    def prepare_clustering_features(self, user_features):
        """Prepare features for K-means clustering"""
        print("\n" + "=" * 60)
        print("Preparing Features for Clustering...")
        print("=" * 60)
        
        # Select numeric features for clustering
        feature_cols = ["avg_rating_given", "rating_count", "rating_variance"]
        
        # Assemble features into a vector
        assembler = VectorAssembler(
            inputCols=feature_cols,
            outputCol="features_raw"
        )
        
        assembled_df = assembler.transform(user_features)
        
        # Scale features (important for K-means)
        scaler = StandardScaler(
            inputCol="features_raw",
            outputCol="features",
            withStd=True,
            withMean=True
        )
        
        scaler_model = scaler.fit(assembled_df)
        scaled_df = scaler_model.transform(assembled_df)
        
        print("✓ Features assembled and scaled")
        
        return scaled_df
    
    def perform_clustering(self, scaled_df):
        """Perform K-means clustering"""
        print("\n" + "=" * 60)
        print("Performing K-Means Clustering...")
        print("=" * 60)
        
        # Try different K values to find optimal (Elbow method)
        print("\nEvaluating different cluster counts...")
        
        k_values = [3, 4, 5, 6, 7]
        silhouette_scores = []
        
        for k in k_values:
            kmeans = KMeans(k=k, seed=42, featuresCol="features")
            model = kmeans.fit(scaled_df)
            predictions = model.transform(scaled_df)
            
            evaluator = ClusteringEvaluator()
            score = evaluator.evaluate(predictions)
            silhouette_scores.append((k, score))
            print(f"K={k}, Silhouette Score={score:.4f}")
        
        # Use K=5 for our 5 user types
        optimal_k = 5
        print(f"\n✓ Using K={optimal_k} clusters")
        
        # Train final model
        kmeans = KMeans(k=optimal_k, seed=42, featuresCol="features")
        model = kmeans.fit(scaled_df)
        
        # Make predictions
        clustered_df = model.transform(scaled_df)
        
        # Rename prediction column
        clustered_df = clustered_df.withColumnRenamed("prediction", "cluster_id")
        
        print("\nCluster distribution:")
        clustered_df.groupBy("cluster_id").count().orderBy("cluster_id").show()
        
        return clustered_df
    
    def label_clusters(self, clustered_df):
        """Assign meaningful labels to clusters based on characteristics"""
        print("\n" + "=" * 60)
        print("Labeling Clusters...")
        print("=" * 60)
        
        # Calculate cluster characteristics
        cluster_stats = clustered_df.groupBy("cluster_id").agg(
            avg("avg_rating_given").alias("avg_rating"),
            avg("rating_count").alias("avg_count"),
            avg("rating_variance").alias("avg_variance"),
            count("*").alias("user_count")
        ).orderBy("cluster_id")
        
        print("\nCluster characteristics:")
        cluster_stats.show(truncate=False)
        
        # Collect cluster stats to determine labels
        cluster_data = cluster_stats.collect()
        
        # Create a mapping based on characteristics
        cluster_labels = {}
        
        for row in cluster_data:
            cluster_id = row["cluster_id"]
            avg_rating = row["avg_rating"]
            avg_count = row["avg_count"]
            avg_variance = row["avg_variance"]
            
            # Label based on characteristics
            if avg_rating >= 4.0:
                label = "generous_rater"
            elif avg_rating <= 2.5:
                label = "harsh_critic"
            elif avg_count >= 500:
                label = "super_user"
            elif avg_count <= 50:
                label = "casual_viewer"
            else:
                label = "balanced_reviewer"
            
            cluster_labels[cluster_id] = label
        
        # Create a mapping expression
        mapping_expr = "CASE "
        for cluster_id, label in cluster_labels.items():
            mapping_expr += f"WHEN cluster_id = {cluster_id} THEN '{label}' "
        mapping_expr += "END"
        
        # Apply labels
        labeled_df = clustered_df.withColumn(
            "cluster_label",
            expr(mapping_expr)
        )
        
        print("\nCluster labels assigned:")
        labeled_df.groupBy("cluster_id", "cluster_label").count().orderBy("cluster_id").show(truncate=False)
        
        return labeled_df
    
    def show_insights(self, labeled_df):
        """Display insights about each cluster"""
        print("\n" + "=" * 60)
        print("CLUSTER INSIGHTS")
        print("=" * 60)
        
        for label in ["generous_rater", "harsh_critic", "super_user", "casual_viewer", "balanced_reviewer"]:
            cluster_users = labeled_df.filter(col("cluster_label") == label)
            
            if cluster_users.count() > 0:
                print(f"\n{label.upper().replace('_', ' ')}:")
                print("-" * 60)
                
                cluster_users.select(
                    "userId",
                    col("avg_rating_given").cast("decimal(3,2)"),
                    "rating_count",
                    col("rating_variance").cast("decimal(3,2)"),
                    "preferred_genres"
                ).show(5, truncate=False)
    
    def save_to_hdfs(self, labeled_df):
        """Save results to HDFS"""
        print("\n" + "=" * 60)
        print("Saving Results to HDFS...")
        print("=" * 60)
        
        output_path = "hdfs://namenode:9000/movie-data/processed/user_clusters"
        
        # Select only the columns we want to save
        results_df = labeled_df.select(
            "userId",
            "cluster_id",
            "cluster_label",
            "avg_rating_given",
            "rating_count",
            "rating_variance",
            "preferred_genres",
            "activity_level"
        )
        
        results_df.coalesce(1).write.mode("overwrite").csv(
            output_path,
            header=True
        )
        
        print(f"✓ Results saved to HDFS: {output_path}")
    
    def save_to_postgres(self, labeled_df):
        """Save results to PostgreSQL"""
        print("\n" + "=" * 60)
        print("Saving Results to PostgreSQL...")
        print("=" * 60)
        
        try:
            # Select and prepare columns for database
            results_df = labeled_df.select(
                col("userId").cast("integer").alias("user_id"),
                col("cluster_id").cast("integer"),
                col("cluster_label"),
                col("avg_rating_given").cast("decimal(3,2)"),
                col("rating_count").cast("integer"),
                col("rating_variance").cast("decimal(3,2)"),
                col("preferred_genres"),
                col("activity_level")
            )
            
            results_df.write.jdbc(
                url=self.postgres_url,
                table="user_clusters",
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
        print("MODULE 3: USER SEGMENTATION")
        print("=" * 60)
        
        try:
            # Step 1: Load data
            self.load_data()
            
            # Step 2: Calculate user features
            user_features = self.calculate_user_features()
            
            # Step 3: Prepare features for clustering
            scaled_df = self.prepare_clustering_features(user_features)
            
            # Step 4: Perform K-means clustering
            clustered_df = self.perform_clustering(scaled_df)
            
            # Step 5: Label clusters
            labeled_df = self.label_clusters(clustered_df)
            
            # Step 6: Show insights
            self.show_insights(labeled_df)
            
            # Step 7: Save to HDFS
            self.save_to_hdfs(labeled_df)
            
            # Step 8: Save to PostgreSQL
            self.save_to_postgres(labeled_df)
            
            print("\n" + "=" * 60)
            print("✓ MODULE 3 COMPLETE!")
            print("=" * 60)
            
        except Exception as e:
            print(f"\n✗ Error: {e}")
            import traceback
            traceback.print_exc()
        
        finally:
            self.spark.stop()

if __name__ == "__main__":
    module = UserSegmentation()
    module.run()