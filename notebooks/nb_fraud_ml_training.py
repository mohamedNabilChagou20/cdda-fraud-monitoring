#!/usr/bin/env python
# coding: utf-8

# ## nb_fraud_ml_training
# 
# null

# In[3]:


from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

extract_prob_1 = F.udf(lambda v: float(v[1]) if v is not None and len(v) > 1 else 0.0, DoubleType())

scored_df = (
    rf_model.transform(model_df.withColumn("class_weight", F.lit(1.0)))
    .withColumn("fraud_probability", extract_prob_1(F.col("probability")))
    .withColumn("predicted_fraud", F.col("prediction").cast("int"))
    .withColumn(
        "risk_tier",
        F.when(F.col("fraud_probability") >= 0.70, F.lit("High"))
        .when(F.col("fraud_probability") >= 0.30, F.lit("Medium"))
        .otherwise(F.lit("Low")),
    )
    .drop("features", "rawPrediction", "probability", "class_weight")
)

scored_df.write.mode("overwrite").format("delta").saveAsTable("lh_fraud_monitoring.gold_fraud_predictions")
print("Saved lh_fraud_monitoring.gold_fraud_predictions; row count:", spark.table("lh_fraud_monitoring.gold_fraud_predictions").count())
spark.table("lh_fraud_monitoring.gold_fraud_predictions").groupBy("is_fraud", "risk_tier").count().orderBy("is_fraud", "risk_tier").show()

