from flask import Flask, render_template, request, send_file
import pandas as pd
import joblib
import io
import matplotlib
matplotlib.use("Agg")  # for servers (no GUI)
import matplotlib.pyplot as plt

app = Flask(__name__)
model = joblib.load("model.pkl")

REQUIRED_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=140)
    plt.close(fig)
    buf.seek(0)
    import base64
    return base64.b64encode(buf.getvalue()).decode("utf-8")

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    error = None
    charts = None
    top_rows = None

    if request.method == "POST":
        file = request.files.get("file")

        if not file or file.filename == "":
            error = "Please upload a CSV file."
            return render_template("index.html", result=result, error=error)

        if not file.filename.lower().endswith(".csv"):
            error = "Only CSV files are allowed."
            return render_template("index.html", result=result, error=error)

        try:
            df = pd.read_csv(file)

            # Validate columns
            missing = [c for c in REQUIRED_COLS if c not in df.columns]
            if missing:
                error = f"Missing columns: {', '.join(missing[:8])}" + ("..." if len(missing) > 8 else "")
                return render_template("index.html", result=result, error=error)

            X = df[REQUIRED_COLS]

            # Risk score (%)
            proba = model.predict_proba(X)[:, 1]  # probability of fraud (class=1)
            pred = (proba >= 0.5).astype(int)     # threshold (you can tune later)

            total = len(pred)
            fraud_count = int((pred == 1).sum())
            safe_count = total - fraud_count
            fraud_pct = round((fraud_count / total) * 100, 2) if total else 0

            # Add predictions to df for reporting/table
            out_df = df.copy()
            out_df["fraud_probability"] = (proba * 100).round(2)
            out_df["prediction"] = pred  # 1=fraud, 0=safe

            # Top suspicious (by probability)
            top = out_df.sort_values("fraud_probability", ascending=False).head(10)
            show_cols = ["Time", "Amount", "fraud_probability", "prediction"]
            top_rows = top[show_cols].to_dict(orient="records")

            # Charts
            # 1) Fraud vs Safe
            fig1 = plt.figure()
            plt.bar(["Safe", "Fraud"], [safe_count, fraud_count])
            plt.title("Predicted Transactions Count")
            chart1 = fig_to_base64(fig1)

            # 2) Probability distribution (hist)
            fig2 = plt.figure()
            plt.hist(out_df["fraud_probability"], bins=30)
            plt.title("Fraud Probability Distribution (%)")
            plt.xlabel("Fraud probability (%)")
            plt.ylabel("Count")
            chart2 = fig_to_base64(fig2)

            charts = {"bar": chart1, "hist": chart2}

            result = {
                "total": total,
                "fraud": fraud_count,
                "safe": safe_count,
                "fraud_pct": fraud_pct,
            }

            # Store for download in session-less way: keep in memory via global (simple)
            # Better approach later: session or file storage
            app.config["LAST_REPORT_DF"] = out_df

        except Exception as e:
            error = f"Error reading/predicting file: {str(e)}"

    return render_template("index.html", result=result, error=error, charts=charts, top_rows=top_rows)

@app.route("/download-report")
def download_report():
    df = app.config.get("LAST_REPORT_DF")
    if df is None:
        return "No report to download yet. Upload a file first.", 400

    buf = io.StringIO()
    df.to_csv(buf, index=False)
    mem = io.BytesIO(buf.getvalue().encode("utf-8"))
    mem.seek(0)

    return send_file(
        mem,
        mimetype="text/csv",
        as_attachment=True,
        download_name="fraud_report.csv"
    )

if __name__ == "__main__":
    app.run(debug=True)