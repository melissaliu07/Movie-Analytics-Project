from pyspark.sql import SparkSession
from pyspark.sql.functions import avg, stddev, count, col, expr

class RatingStatistics:
    def __init__(self):
        print("Initializing Spark Session...")
        self.spark = SparkSession.builder \
            .appName("Module1-RatingStatistics") \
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
        """Load data from HDFS"""
        print("\n" + "=" * 60)
        print("Loading movies data from HDFS...")
        print("=" * 60)
        
        self.movies_df = self.spark.read.csv(
            "hdfs://namenode:9000/movie-data/raw/movies.csv",
            header=True,
            inferSchema=True
        )
        
        print("\nLoading ratings data from HDFS...")
        self.ratings_df = self.spark.read.csv(
            "hdfs://namenode:9000/movie-data/raw/ratings.csv",
            header=True,
            inferSchema=True
        )
        
        movies_count = self.movies_df.count()
        ratings_count = self.ratings_df.count()
        
        print(f"\n✓ Movies loaded: {movies_count:,}")
        print(f"✓ Ratings loaded: {ratings_count:,}")
        
        print("\nSample movies data:")
        self.movies_df.show(5, truncate=False)
        
        print("\nSample ratings data:")
        self.ratings_df.show(5)
    
    def calculate_statistics(self):
        """Calculate basic rating statistics"""
        print("\n" + "=" * 60)
        print("Calculating Rating Statistics...")
        print("=" * 60)
        
        # Calculate stats per movie
        stats_df = self.ratings_df.groupBy("movieId").agg(
            avg("rating").alias("avg_rating"),
            expr("percentile_approx(rating, 0.5)").alias("median_rating"),
            stddev("rating").alias("std_dev"),
            count("rating").alias("rating_count")
        )
        
        # Join with movie information
        results_df = stats_df.join(
            self.movies_df,
            stats_df.movieId == self.movies_df.movieId,
            "inner"
        ).select(
            stats_df.movieId.alias("movie_id"),
            self.movies_df.title.alias("movie_title"),
            col("avg_rating").cast("decimal(3,2)"),
            col("median_rating").cast("decimal(3,2)"),
            col("std_dev").cast("decimal(3,2)"),
            col("rating_count").cast("integer"),
            self.movies_df.genres
        )
        
        results_count = results_df.count()
        print(f"\n✓ Calculated statistics for {results_count:,} movies")
        
        return results_df
    
    def show_insights(self, results_df):
        """Display interesting insights from the data"""
        print("\n" + "=" * 60)
        print("TOP 10 MOST RATED MOVIES")
        print("=" * 60)
        results_df.orderBy(col("rating_count").desc()).show(10, truncate=False)
        
        print("\n" + "=" * 60)
        print("TOP 10 HIGHEST RATED MOVIES (min 1000 ratings)")
        print("=" * 60)
        results_df.filter(col("rating_count") >= 1000) \
            .orderBy(col("avg_rating").desc()) \
            .show(10, truncate=False)
        
        print("\n" + "=" * 60)
        print("MOVIES WITH MOST CONSISTENT RATINGS (lowest std dev, min 1000 ratings)")
        print("=" * 60)
        results_df.filter(col("rating_count") >= 1000) \
            .orderBy(col("std_dev").asc()) \
            .show(10, truncate=False)
    
    def save_to_hdfs(self, results_df):
        """Save results to HDFS as CSV"""
        print("\n" + "=" * 60)
        print("Saving Results to HDFS...")
        print("=" * 60)
        
        output_path = "hdfs://namenode:9000/movie-data/processed/rating_statistics"
        
        results_df.coalesce(1).write.mode("overwrite").csv(
            output_path,
            header=True
        )
        
        print(f"✓ Results saved to HDFS: {output_path}")
    
    def save_to_postgres(self, results_df):
        """Save results to PostgreSQL"""
        print("\n" + "=" * 60)
        print("Saving Results to PostgreSQL...")
        print("=" * 60)
        
        try:
            results_df.write.jdbc(
                url=self.postgres_url,
                table="rating_statistics",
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
        print("MODULE 1: RATING STATISTICS")
        print("=" * 60)
        
        try:
            # Step 1: Load data
            self.load_data()
            
            # Step 2: Calculate statistics
            results_df = self.calculate_statistics()
            
            # Step 3: Show insights
            self.show_insights(results_df)
            
            # Step 4: Save to HDFS
            self.save_to_hdfs(results_df)
            
            # Step 5: Save to PostgreSQL
            self.save_to_postgres(results_df)
            
            print("\n" + "=" * 60)
            print("✓ MODULE 1 COMPLETE!")
            print("=" * 60)
            
        except Exception as e:
            print(f"\n✗ Error: {e}")
            import traceback
            traceback.print_exc()
        
        finally:
            self.spark.stop()

if __name__ == "__main__":
    module = RatingStatistics()
    module.run()