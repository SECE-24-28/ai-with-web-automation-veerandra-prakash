if app_mode == "Audio to Speech Sentiment Integrated":
    st.title("📊 Audio to Speech Sentiment Integrated Pipeline")
    st.write("Convert speech to text and instantly extract the underlying emotional tone and sentiment metrics.")

    uploaded_file = st.file_uploader("Upload Audio File for Full Analytics", type=["wav", "mp3", "m4a", "ogg"])

    if uploaded_file is not None:
        st.audio(uploaded_file, format="audio/wav")
        
        if st.button("Run Full Sentiment Pipeline"):
            with st.spinner("Processing pipeline (Transcribing + Analyzing Sentiment)..."):
                # Save uploaded file temporarily
                temp_filename = f"temp_{uploaded_file.name}"
                with open(temp_filename, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                try:
                    # Step 1: Speech to Text
                    transcript = transcribe_audio(temp_filename)
                    
                    # Step 2: Sentiment Analysis
                    if transcript.strip():
                        sentiment_result = sentiment_analyzer(transcript)[0]
                        label = sentiment_result['label']
                        score = sentiment_result['score']
                        
                        # Display Results in organized Columns
                        st.success("Pipeline Execution Complete!")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.subheader("📝 Extracted Transcript")
                            st.info(transcript)
                            
                        with col2:
                            st.subheader("🎭 Sentiment Analysis Output")
                            
                            # Visual cues based on sentiment results
                            if label == "POSITIVE":
                                st.metric(label="Sentiment", value="😊 POSITIVE", delta=f"{score:.2%}")
                            else:
                                st.metric(label="Sentiment", value="😔 NEGATIVE", delta=f"-{score:.2%}", delta_color="inverse")
                                
                            st.progress(score)
                            st.caption(f"Confidence Score: {score:.4f}")
                    else:
                        st.warning("The audio file generated an empty transcript. Could not analyze sentiment.")
                        
                except Exception as e:
                    st.error(f"Pipeline error: {e}")
                finally:
                    # Cleanup temporary file
                    if os.path.exists(temp_filename):
                        os.remove(temp_filename)