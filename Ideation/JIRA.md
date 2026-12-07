Status:


### 1. Component
	- Accounting
	- Cash Management
	- Collections
	- Contract End of Life
	- Contract Servicing
	- Party
	- Pricing
	
	
<br>
<br>


### 1. Jira statuses

| **Status**            | **Simple meaning**                                                                                  |
| --------------------------- | --------------------------------------------------------------------------------------------------------- |
| **Open / To Do**      | Ticket is created but work has not started.                                                               |
| **In Progress**       | Someone is actively working on it.                                                                        |
| **On Hold / Pending** | Work is temporarily stopped, often waiting for information, approval, customer response, or another team. |
| **Blocked**           | Work cannot continue because of a dependency or problem.                                                  |
| **In Review**         | Work is completed but needs peer/technical review.                                                        |
| **Ready for Testing** | Development/fix is complete and ready for QA/testing.                                                     |
| **In Testing / QA**   | The fix/change is currently being tested.                                                                 |
| **Resolved**          | A solution has been provided or the technical work is complete.                                           |
| **Done / Closed**     | All required work is finished and the ticket is considered complete.                                      |
| **Reopened**          | The ticket was previously resolved/closed but the problem occurred again or the fix was unsuccessful.     |
| **Cancelled**         | The ticket is no longer required                                                                          |

<br>
<br>


### 2. Types of Issues in JIRA

| Issue Type | Meaning | Example in Asset Finance (AF) |
| :--- | :--- | :--- |
| **Epic** | A large piece of work containing multiple stories or tasks | Implement a new Loan Origination module |
| **Story** | A requirement or feature requested by a user | Add a new field to the Contract screen |
| **Task** | General work that needs to be completed | Configure RabbitMQ on the application server |
| **Bug** | A defect or something not working as expected | Contract creation fails with validation error |
| **Sub-task** | A smaller activity within a parent issue | Update SQL stored procedure as part of a bug fix |
| **Improvement** | Enhancement to existing functionality | Improve Contract Search performance |
| **Spike** | Investigation or research before implementation | Investigate why workflow processing is slow |


<br>
<br>



### 3. Types of Priority in JIRA

| Priority | Meaning | Example in Asset Finance (AF) |
| :--- | :--- | :--- |
| **Highest** | Extremely critical, requires immediate attention | AF production application is completely down |
| **High** | Serious issue that needs urgent resolution | Contract activation failing for multiple customers |
| **Medium** | Normal issue that needs to be resolved | One contract is stuck in a workflow |
| **Low** | Minor issue with limited business impact | Minor UI issue on the Contract screen |
| **Lowest** | Very minor issue, can be addressed later | Spelling mistake on a screen |