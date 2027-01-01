def search_documents(query):

    print("\nSTEP 1: Generating query embedding...")

    try:
        query_embedding = get_embedding(query)

        print("STEP 2: Query embedding generated successfully!")

        print("STEP 3: Searching in ChromaDB...")

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=3
        )

        print("STEP 4: ChromaDB search completed!")

        print("\n========== SEARCH RESULTS ==========")

        for index, document in enumerate(results["documents"][0]):

            distance = results["distances"][0][index]

            print(f"\nRank: {index + 1}")
            print("Document:", document)
            print("Cosine Distance:", round(distance, 4))

    except Exception as error:

        print("\nSEARCH ERROR:", error)