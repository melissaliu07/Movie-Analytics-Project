from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, avg, count, expr, regexp_extract, 
    from_unixtime, datediff, to_date, year, when
)
from pyspark.sql.types import IntegerType

class TemporalAnalysis:
    def __init__(self):
        print("Initializing Spark Session...")
        self.spark = SparkSession.builder \
            .appName("Module2-TemporalAnalysis") \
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
        """Load movies and ratings data from HDFS"""
        print("\n" + "=" * 60)
        print("Loading Data from HDFS...")
        print("=" * 60)
        
        # Load movies
        self.movies_df = self.spark.read.csv(
            "hdfs://namenode:9000/movie-data/raw/movies.csv",
            header=True,
            inferSchema=True
        )
        
        # Extract release year from title (e.g., "Toy Story (1995)")
        self.movies_df = self.movies_df.withColumn(
            "release_year",
            regexp_extract(col("title"), r"\((\d{4})\)", 1).cast(IntegerType())
        )
        
        print(f"✓ Movies loaded: {self.movies_df.count():,}")
        print("\nSample movies with release years:")
        self.movies_df.select("movieId", "title", "release_year").show(5, truncate=False)
        
        # Load ratings
        self.ratings_df = self.spark.read.csv(
            "hdfs://namenode:9000/movie-data/raw/ratings.csv",
            header=True,
            inferSchema=True
        )
        
        # Convert Unix timestamp to readable date
        self.ratings_df = self.ratings_df.withColumn(
            "rating_date",
            to_date(from_unixtime(col("timestamp")))
        )
        
        print(f"✓ Ratings loaded: {self.ratings_df.count():,}")
        print("\nSample ratings with dates:")
        self.ratings_df.select("movieId", "rating", "rating_date").show(5)
    
    def calculate_temporal_patterns(self):
        """Calculate how ratings change over time"""
        print("\n" + "=" * 60)
        print("Calculating Temporal Patterns...")
        print("=" * 60)
        
        # Join movies with ratings
        movies_ratings = self.ratings_df.join(
            self.movies_df.select("movieId", "title", "release_year"),
            "movieId"
        )
        
        # Create release date (January 1st of release year)
        movies_ratings = movies_ratings.withColumn(
            "release_date",
            to_date(expr("concat(release_year, '-01-01')"))
        )
        
        # Calculate days since release
        movies_ratings = movies_ratings.withColumn(
            "days_since_release",
            datediff(col("rating_date"), col("release_date"))
        )
        
        # Filter out negative days (ratings before release - data errors)
        movies_ratings = movies_ratings.filter(col("days_since_release") >= 0)
        
        print("\nSample data with days since release:")
        movies_ratings.select("title", "rating", "release_date", "rating_date", "days_since_release") \
            .show(10, truncate=False)
        
        # Categorize ratings by time period
        movies_ratings = movies_ratings.withColumn(
            "time_period",
            when(col("days_since_release") <= 7, "week1")
            .when(col("days_since_release") <= 30, "month1")
            .when(col("days_since_release") <= 365, "year1")
            .otherwise("after_year1")
        )
        
        return movies_ratings
    
    def analyze_rating_evolution(self, movies_ratings):
        """Analyze how ratings evolve from release to later periods"""
        print("\n" + "=" * 60)
        print("Analyzing Rating Evolution...")
        print("=" * 60)
        
        # Calculate average rating per movie per time period
        period_stats = movies_ratings.groupBy("movieId", "title", "time_period").agg(
            avg("rating").alias("avg_rating"),
            count("rating").alias("rating_count")
        )
        
        # Pivot to get columns for each time period
        pivoted = period_stats.groupBy("movieId", "title").pivot("time_period").agg(
            expr("first(avg_rating)").alias("avg"),
            expr("first(rating_count)").alias("count")
        )
        
        # Calculate overall statistics
        overall_stats = movies_ratings.groupBy("movieId", "title").agg(
            avg("rating").alias("overall_avg"),
            count("rating").alias("total_ratings")
        )
        
        # Join pivoted data with overall stats
        results_df = pivoted.join(overall_stats, ["movieId", "title"])
        
        # Select and rename columns for clarity
        results_df = results_df.select(
            col("movieId").alias("movie_id"),
            col("title").alias("movie_title"),
            col("week1_avg").cast("decimal(3,2)").alias("week1_avg"),
            col("month1_avg").cast("decimal(3,2)").alias("month1_avg"),
            col("year1_avg").cast("decimal(3,2)").alias("year1_avg"),
            col("overall_avg").cast("decimal(3,2)"),
            col("total_ratings").cast("integer")
        )
        
        # Filter movies with sufficient data (at least 50 ratings)
        results_df = results_df.filter(col("total_ratings") >= 50)
        
        # Calculate rating stability (difference between early and later ratings)
        results_df = results_df.withColumn(
            "rating_stability",
            when(col("week1_avg").isNotNull() & col("year1_avg").isNotNull(),
                 (col("year1_avg") - col("week1_avg")).cast("decimal(3,2)")
            ).otherwise(None)
        )
        
        # Classify pattern type
        results_df = results_df.withColumn(
            "pattern_type",
            when(col("rating_stability") > 0.3, "sleeper_hit")
            .when(col("rating_stability") < -0.3, "hype_failure")
            .when(col("rating_stability").isNull(), "insufficient_data")
            .otherwise("stable")
        )
        
        # Determine rating trend
        results_df = results_df.withColumn(
            "rating_trend",
            when(col("rating_stability") > 0, "improving")
            .when(col("rating_stability") < 0, "declining")
            .otherwise("stable")
        )
        
        print(f"\n✓ Analyzed {results_df.count():,} movies with sufficient data")
        
        return results_df
    
    def show_insights(self, results_df):
        """Display interesting temporal patterns"""
        print("\n" + "=" * 60)
        print("SLEEPER HITS (ratings improved significantly over time)")
        print("=" * 60)
        results_df.filter(col("pattern_type") == "sleeper_hit") \
            .orderBy(col("rating_stability").desc()) \
            .select("movie_title", "week1_avg", "year1_avg", "rating_stability", "total_ratings") \
            .show(10, truncate=False)
        
        print("\n" + "=" * 60)
        print("HYPE FAILURES (ratings declined significantly over time)")
        print("=" * 60)
        results_df.filter(col("pattern_type") == "hype_failure") \
            .orderBy(col("rating_stability").asc()) \
            .select("movie_title", "week1_avg", "year1_avg", "rating_stability", "total_ratings") \
            .show(10, truncate=False)
        
        print("\n" + "=" * 60)
        print("STABLE CLASSICS (consistent ratings over time)")
        print("=" * 60)
        results_df.filter(col("pattern_type") == "stable") \
            .filter(col("overall_avg") >= 4.0) \
            .orderBy(col("total_ratings").desc()) \
            .select("movie_title", "week1_avg", "month1_avg", "year1_avg", "overall_avg", "total_ratings") \
            .show(10, truncate=False)
        
        # Summary statistics
        print("\n" + "=" * 60)
        print("PATTERN DISTRIBUTION")
        print("=" * 60)
        results_df.groupBy("pattern_type").count().orderBy(col("count").desc()).show()
    
    def save_to_hdfs(self, results_df):
        """Save results to HDFS"""
        print("\n" + "=" * 60)
        print("Saving Results to HDFS...")
        print("=" * 60)
        
        output_path = "hdfs://namenode:9000/movie-data/processed/temporal_analysis"
        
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
            # Add release_date column (set to NULL for now, can be enhanced later)
            results_df = results_df.withColumn("release_date", expr("NULL").cast("date"))
            
            results_df.write.jdbc(
                url=self.postgres_url,
                table="temporal_analysis",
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
        print("MODULE 2: TEMPORAL ANALYSIS")
        print("=" * 60)
        
        try:
            # Step 1: Load data
            self.load_data()
            
            # Step 2: Calculate temporal patterns
            movies_ratings = self.calculate_temporal_patterns()
            
            # Step 3: Analyze rating evolution
            results_df = self.analyze_rating_evolution(movies_ratings)
            
            # Step 4: Show insights
            self.show_insights(results_df)
            
            # Step 5: Save to HDFS
            self.save_to_hdfs(results_df)
            
            # Step 6: Save to PostgreSQL
            self.save_to_postgres(results_df)
            
            print("\n" + "=" * 60)
            print("✓ MODULE 2 COMPLETE!")
            print("=" * 60)
            
        except Exception as e:
            print(f"\n✗ Error: {e}")
            import traceback
            traceback.print_exc()
        
        finally:
            self.spark.stop()

if __name__ == "__main__":
    module = TemporalAnalysis()
    module.run()