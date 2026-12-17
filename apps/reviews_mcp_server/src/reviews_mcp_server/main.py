from fastmcp import FastMCP
from reviews_mcp_server.utils import process_reviews_context, retrieve_pre_filtered_reviews_data

mcp = FastMCP("reviews_mcp_server")

@mcp.tool()
def get_formatted_reviews_context(query: str, item_list: list[str], top_k: int = 5) -> str:

    """Get the top k reviews matching a query for a list of pre filtered items.
    
    Args:
        query: The query to get the top k reviews for
        item_list: The list of item IDs to pre filter for before running the query
        top_k: The number of reviews to retrieve, this should be at least 20 if multiple items are pre filtered
    
    Returns:
        A string of the top k context chunks with IDs prepending each chunk, each representing a review for a given inventory item for a given query.
    """

    context = retrieve_pre_filtered_reviews_data(query, item_list, top_k)
    formatted_context = process_reviews_context(context)

    return formatted_context

if __name__ == "__main__":
    mcp.run(transport="http", host="0.0.0.0", port=8000)