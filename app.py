            if probability >= THRESHOLD:
                st.error("Higher predicted risk")
            else:
                st.success("Lower predicted risk")

        with col2:
            st.metric(
                "Predicted probability for class 1",
                f"{probability:.2%}"
            )

        st.progress(float(probability))

        st.caption(
            f"Model class prediction: {prediction} | "
            f"Decision threshold: {THRESHOLD:.3f}"
        )

        with st.expander("View model input features"):
            st.dataframe(input_df.T.rename(columns={0: "Value"}))

    except Exception as e:
        st.error(f"Prediction error: {e}")


# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------

st.divider()

