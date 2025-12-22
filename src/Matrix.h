/**
 * @file Linear_Algebra/src/Matrix.h
 * @author Aravindhkumar Samathur Kalimuthu
 * @date   2025-Nov-10
 */
 
#ifndef MATRIX2_H
#define MATRIX2_H

#include <iostream>
#include <new>
#include <algorithm>
#include <stdexcept>
#include <cmath>
#include <cassert>
#include <random>

#include "Vector.h"
#include "Iterator.h"

// Matrix entries are stored in row major.
template <class T>
class Matrix2
{
public:
    using iterator = Iterator<T>;
    /**
     * Default constructor.
     * Construct a 1x1 matrix initialized to zero. Memory is allocated and the single element is value initialized
     */
    Matrix2();

    /**
     * Constructs a matrix with the specified number of rows and columns.
     * Allocates memory for a row-major matrix of size nRows × nCols and initializes all elements to zero.
     * @param nRows Number of rows.
     * @param nCols Number of columns.
     */
    Matrix2(int nRows, int nCols);

    /**
     * Constructs a matrix with the specified dimensions using external data.
     * Allocates internal storage for a row-major matrix of size nRows × nCols and copies elements from the input data buffer.
     * @param nRows nRows Number of rows.
     * @param nCols nCols Number of columns.
     * @param inputData inputData Pointer to a contiguous array of size nRows × nCols stored in row-major order.
     * @note The input data is copied, ownership of inputData remains with the caller.
     */
    explicit Matrix2(int nRows, int nCols, const T* inputData);

    /**
     * @brief Copy constructor.
     * Constructs a deep copy of the given matrix.
     * Allocates new storage and copies all elements from rhs.
     * @param rhs  Matrix to copy from.
     */
    Matrix2(const Matrix2<T>& rhs);

    /**
     * @brief Move constructor.
     * Transfers ownership of the internal data from rhs to this object.
     * After the move, rhs is left in a valid but empty state.
     * @param rhs Matrix to move from.
     */
    Matrix2(Matrix2<T>&& rhs) noexcept;

    /**
     * @brief Returns an iterator to the first element of the container.
     * The iterator refers to the element at index 0
     * If the container is empty, the returned iterator is equal to end().
     * @return Iterator pointing to the first element.
     */
    iterator begin()
    {
        return iterator(m_matrixData);
    }

    /**
     * @brief Returns an iterator to the element following the last element.
     * The returned iterator is a past-the-end iterator and must not be dereferenced. It is used to mark the end of a range
     * @return Iterator pointing one past the last element.
     */
    iterator end()
    {
        return iterator(m_matrixData + m_nElements);
    }

    /**
     * @brief Copy assignment operator.
     * Replaces the contents of this matrix with a deep copy of rhs.
     * Existing memory is released and new storage is allocated.
     * @param rhs rhs Matrix to copy from.
     * @return rhs Matrix to copy from.
     */
    Matrix2<T>& operator=(const Matrix2<T>& rhs);

    /**
     * @brief Move assignment operator
     * Releases current resources and takes ownership of rhs's data.
     * After the move, rhs is left in a valid but empty state.
     * @param rhs Matrix to move from.
     * @return Reference to this matrix.
     */
    Matrix2<T>& operator=(Matrix2<T>&& rhs) noexcept;

    /**
     * @brief Destructor.
     * Releases all internally allocated memory.
     */
    ~Matrix2() noexcept;

    /**
     * @brief Sets this matrix to the identity matrix.
     * Modifies the current matrix in place. The matrix must be square.
     * @throw std::runtime_error if the matrix is not square.
     */
    void setToIdentity();

    /**
     * @brief Indicates whether the matrix storage order is row-major.
     * @return True, as Matrix2 always stores elements in row-major order.
     */
    static bool isRowMajor();

    /**
     * @brief Indicates whether the matrix storage order is row-major.
     * @return True, as Matrix2 always stores elements in column-major order.
     */
    static bool isColumnMajor();

    /**
     * @brief Resizes the matrix to the specified dimensions.
     * Releases any previously allocated memory, allocates new storage for a row-major matrix of size numRows × numCols, and initializes all elements to zero.
     * newly created data is updates with zeros
     * @param numRows New number of rows.
     * @param numCols New number of cols.
     * @return True if memory allocation succeeds, false otherwise.
     */
    bool resize(int numRows, int numCols);

    /**
     * @brief Returns the number of rows in the matrix.
     * @return Number of rows.
     */
    [[nodiscard]] int getNumRows() const;

    /**
     * @brief Returns the number of columns in the matrix.
     * @return NUmber of cols.
     */
    [[nodiscard]] int getNumCols() const;

    /**
     * @brief Returns the total number of elements in the matrix.
     * @return Total number of elements (rows * cols)
     */
    [[nodiscard]] int getTotalElements() const;

    /**
     * @brief Retrieves the element at the specified row and column.
     * @param row Zero-based row index.
     * @param col Zero-based column index.
     * @return Const reference to the requested element.
     * @throw std::out_of_range if row or col is out of bounds
     */
    [[nodiscard]] const T& getElement(int row, int col) const;

    /**
     * @brief Sets the value of the element at the specified row and column
     * @param row Zero-based row index.
     * @param col Zero-based column index.
     * @param elementValue Value to assign.
     * @return True if the element was set successfully; false if indices are out of range.
     */
    bool setElement(int row, int col, T elementValue);

    /**
     * @brief Computes the rank of the matrix.
     * The rank is determined by converting the matrix to reduced row echelon form (RREF) and counting the number of non-zero pivot rows.
     * @return Rank of the matrix
     */
    [[nodiscard]] int rank() const;

    /**
     * @brief Computes the determinant of the matrix.
     * For matrices larger than 2×2, the determinant is computed recursively using expansion by minors until 2×2 submatrices are reached
     * @return Determinant of the matrix.
     * @throw std::invalid_argument if the matrix is not square.
     */
    T determinant() const;

    /**
     * @brief Checks whether the matrix is square.
     * @return True if the number of rows equals the number of columns; false otherwise.
     */
    [[nodiscard]] bool isSquare() const;

    /**
     * @brief Checks whether the matrix is symmetric.
     * A matrix is symmetric if it is square and equal to its transpose.
     * @return True if the matrix is symmetric; false otherwise.
     */
    [[nodiscard]] bool isSymmetric() const;

    /**
     * @brief Checks whether the matrix contains at least one non-zero element.
     * @return True if at least one element is non-zero; false if all elements are zero.
     */
    [[nodiscard]] bool isNonZero() const;

    /**
     * @brief Checks whether the matrix is in row echelon form.
     * A matrix is in row echelon form if:
     * - All non-zero rows are above any rows of all zeros.
     * - Each leading entry of a non-zero row is strictly to the right of the leading entry of the previous row.
     * - All entries below a leading entry are zero.
     * @return True if the matrix is in row echelon form; false otherwise.
     */
    [[nodiscard]] bool isRowEchelonForm() const;

    /**
     * @brief Solves a linear system using Gaussian elimination.
     * Solves the system A·x = rhs, where A is this matrix. The solution is computed using Gaussian elimination.
     * @param rhs Pointer to the right-hand side vector of size equal to the number of rows.
     * @param size Size of the rhs and solution vectors.
     * @param solution Pointer to an array where the computed solution will be stored.
     * @return True if the system has a unique solution and was solved successfully. False if the system is singular or dimensions are incompatible.
     * @throw std::invalid_argument if rhs or solution is nullptr or size is invalid.
     * @throw std::runtime_error if a numerical error occurs during elimination.
     */
    bool linSolve(const T* rhs, int size, T* solution);

    /**
     * @brief Performs LU decomposition of the matrix using Doolittle's method.
     * @param L Reference to a Matrix2<T> object where the computed lower triangular matrix will be stored.
     * @param U Reference to a Matrix2<T> object where the computed upper triangular matrix will be stored.
     * @return True if the decomposition succeeds. False if the decomposition fails (e.g., matrix is singular).
     * @throws std::invalid_argument if the current matrix is not square.
     */
    bool decompositionLU(Matrix2<T>& L, Matrix2<T>& U) const;

    /**
     * @brief Performs QR decomposition of the matrix using Householder reflections.
     * This method factors the current matrix A into two matrices Q and R such that: A = Q * R
     * Q is an orthogonal matrix (Q^T * Q = I)
     * R is an upper triangular matrix
     * The decomposition is performed using Householder reflections, which successively zero out the elements below the diagonal to form R while accumulating the orthogonal transformations in Q.
     * @param Q Reference to a Matrix2<T> object where the orthogonal matrix Q will be stored.
     * @param R Reference to a Matrix2<T> object where the upper triangular matrix R will be stored.
     * @return True if the decomposition succeeds. False if the decomposition fails (e.g., numerical instability occurs).
     */
    bool decompositionQR(Matrix2<T>& Q, Matrix2<T>& R) const;

    /**
     * @brief Computes the eigenvalues of a square matrix using the QR algorithm.
     * This method repeatedly performs QR decomposition on the matrix:
     * A_k = Q_k * R_k, then forms the next iteration as: A_{k+1} = R_k * Q_k
     * After sufficient iterations, the matrix converges to an upper triangular (or nearly diagonal) matrix, whose diagonal elements approximate the eigenvalues of the original matrix.
     * @param eigenValues Reference to a std::vector<T> that will be populated with the eigenvalues.
     * @return True if the algorithm successfully converges to a solution. False if the matrix is non-square or if convergence fails within the maximum iterations.
     * @note The matrix must be square.
     */
    bool eigenValuesQR(std::vector<T>& eigenValues) const;

    /**
     * @brief Computes the eigenvector corresponding to a given eigenvalue using the inverse power iteration method.
     * This method iteratively solves (A - λI)x = y to approximate the eigenvector for the specified eigenvalue.
     * The process continues until convergence or a maximum number of iterations is reached. The resulting
     * eigenvector is stored in the provided `eigenVector`.
     * @param eigenValue The eigenvalue whose eigenvector is to be computed.
     * @param eigenVector Reference to a Vector<T> object that will hold the computed eigenvector.
     * @return True if the method successfully computes the eigenvector, otherwise False.
     * @note  The matrix must be square.
     */
    bool inversePowerIteration(const T& eigenValue, Vector<T>& eigenVector) const;

    /**
     * @brief Returns the transpose of the current matrix
     * Each element at position (i, j) is moved to position (j, i).
     * @return A new Matrix2<T> object representing the transpose.
     */
    Matrix2<T> transpose() const;

    /**
     * @brief Computes the inverse of the matrix using Gauss-Jordan elimination.
     *  If the matrix is invertible, a new matrix representing the inverse is returned.
     * @return A pair containing:
     *         - bool: True if the matrix is invertible, False otherwise.
     *         - Matrix2<T>: The inverse matrix (valid only if the first element of the pair is True).
     */
    std::pair<bool, Matrix2<T>> inverse() const;

    /**
     * @brief Converts the matrix into an upper triangular (row echelon) form
     * Uses Gaussian elimination without pivoting. Useful for computing rank and solving linear systems.
     * @return A pair containing:
     *         - True if conversion was successful, False otherwise.
     *         - Matrix2<T>: The resulting upper triangular matrix.
     */
    std::pair<bool, Matrix2<T>> rowEchelonForm() const;

    /**
     * Converts the matrix into reduced row echelon form (RREF) using Gauss-Jordan elimination.
     * The resulting matrix will have leading ones in each row and zeros elsewhere.
     * If the matrix is square and invertible, this will produce the identity matrix.
     * @return A pair containing:
     *         - bool: True if conversion was successful, False otherwise.
     *         - Matrix2<T>: The resulting matrix in reduced row echelon form.
     */
    std::pair<bool, Matrix2<T>> reducedRowEchelonForm() const;

    /**
     * @brief Compares two matrices for equality.
     * Two matrices are considered equal if they have the same dimensions and all corresponding elements are equal.
     * @param rhs Matrix to compare with.
     * @return True if the matrices are equal; false otherwise.
     */
    bool operator == (const Matrix2<T>& rhs) const noexcept;

    /**
     * @brief Adds two matrices element-wise
     * Both matrices must have the same dimensions.
     * @param lhs Left-hand side matrix.
     * @param rhs Right-hand side matrix.
     * @return Resulting matrix after addition.
     */
    template<class U> friend Matrix2<U> operator + (const Matrix2<U>& lhs, const Matrix2<U>& rhs);

    /**
     * @brief Adds a scalar to each element of a matrix.
     * @param lhs Scalar Value.
     * @param rhs Matrix.
     * @return Resulting matrix after scalar addition.
     */
    template<class U> friend Matrix2<U> operator + (const U& lhs, const Matrix2<U>& rhs);

    /**
     * Adds a scalar to each element of a matrix.
     * @param lhs Matrix
     * @param rhs Scalar value.
     * @return Resulting matrix after scalar addition.
     */
    template<class U> friend Matrix2<U> operator + (const Matrix2<U>& lhs, const U& rhs);

    /**
     * Subtracts one matrix from another element-wise.
     * Both matrices must have the same dimensions.
     * @param lhs Left-hand side matrix.
     * @param rhs Right-hand side matrix.
     * @return Resulting matrix after subtraction.
     */
    template<class U> friend Matrix2<U> operator - (const Matrix2<U>& lhs, const Matrix2<U>& rhs);

    /**
     * @brief Subtracts each matrix element from a scalar.
     * @param lhs Scalar Value
     * @param rhs Matrix
     * @return Resulting matrix
     */
    template<class U> friend Matrix2<U> operator - (const U& lhs, const Matrix2<U>& rhs);

    /**
     * @brief Subtracts a scalar from each element of a matrix.
     * @param lhs Matrix.
     * @param rhs Scalar Value.
     * @return Resulting Matrix
     */
    template<class U> friend Matrix2<U> operator - (const Matrix2<U>& lhs, const U& rhs);

    /**
     * @brief Performs matrix multiplication.
     * @param lhs Left-hand side matrix.
     * @param rhs Right-hand side matrix.
     * @return Resulting matrix after multiplication.
     */
    template<class U> friend Matrix2<U> operator * (const Matrix2<U>& lhs, const Matrix2<U>& rhs);

    /**
     * @brief Multiplies each element of a matrix by a scalar.
     * @param lhs Scalar value.
     * @param rhs Matrix.
     * @return Resulting matrix after scalar multiplication.
     */
    template<class U> friend Matrix2<U> operator * (const U& lhs, const Matrix2<U>& rhs);

    /**
     * @brief Multiplies each element of a matrix by a scalar.
     * @param lhs Matrix.
     * @param rhs Scalar value.
     * @return Resulting matrix after scalar multiplication.
     */
    template<class U> friend Matrix2<U> operator * (const Matrix2<U>& lhs, const U& rhs);

    /**
     * @brief Outputs the matrix to an output stream.
     * Elements are printed in row-major order in a readable matrix format.
     * @param out Output stream.
     * @param rhs Matrix to output.
     * @return Reference to the output stream.
     */
    template<class U> friend std::ostream& operator<<(std::ostream& out, const Matrix2<U>& rhs);

    /**
     * @brief Multiplies a matrix with a vector.
     * The number of columns in the matrix must match the size of the vecto
     * @param lhs Matrix.
     * @param rhs Vector.
     * @return Resulting vector after multiplication.
     */
    template<class U> friend Vector<U> operator * (const Matrix2<U>& lhs, const Vector<U>& rhs);

    /**
     * @brief Separates the matrix into two matrices based on a column index.
     * This method splits the current matrix column-wise into two matrices:
     * - matrix1 receives the columns from index 0 up to (but not including) colNum
     * - matrix2 receives the columns from colNum to the last column
     * Both output matrices are resized and populated accordingly. The current matrix remains unchanged.
     * @param matrix1 Output matrix containing the left portion of the matrix.
     * @param matrix2 Output matrix containing the right portion of the matrix.
     * @param colNum Column index at which the matrix is split.
     * @return True if the separation succeeds; false if colNum is out of range or memory allocation fails.
   */
    bool separate(Matrix2<T>& matrix1, Matrix2<T>& matrix2, const int& colNum);

    /**
     * @brief Computes Principal Component Analysis (PCA) on the input dataset.
     * This method performs PCA by:
     * 1. Computing the mean of each column (feature-wise mean).
     * 2. Centering the data by subtracting the column means from each row.
     * 3. Computing the covariance matrix of the centered data.
     * 4. Computing the eigenvectors of the covariance matrix.
     * The resulting eigenvectors represent the principal component directions.
     * @param components Matrix that will be filled with the eigenvector components (principal components).
     * @return true if PCA computation succeeds; false otherwise.
     */
    bool computePCA(Matrix2<T>& components);
private:
    /**
     * @brief Finds the row index containing the maximum absolute element in a given column.
     * Searches the specified column starting from `startingRow` to the last row and returns
     * the index of the row with the largest absolute value in that column.
     * This method is typically used for partial pivoting in Gaussian elimination.
     * @param colIndex Index of the column to search.
     * @param startingRow index from which the search begins.
     * @return Index of the row containing the maximum absolute element in the column.
     */
    [[nodiscard]] int findRowWithMaximumElement(int colIndex, int startingRow) const;

    /**
     * @brief Compares this matrix with another matrix within a specified tolerance.
     * The two matrices must have the same dimensions. The comparison is performed by computing the cumulative sum of absolute differences between corresponding
     * elements. If this cumulative difference is less than the given tolerance, the matrices are considered equal.
     * @param matrix1 Matrix to compare against.
     * @param tolerance Allowed tolerance for the cumulative difference.
     * @return True if the matrices are considered equal within the given tolerance; false otherwise.
     */
    bool compare(const Matrix2<T>& matrix1, const double& tolerance) const;

    /**
     * @brief Checks whether two scalar values are close enough within a tolerance.
     * The comparison uses a combination of absolute and relative tolerances. Two values f1 and f2 are considered close enough if:
     * |f1 − f2| ≤ max(absTol, relativeTol × max(|f1|, |f2|))
     * where:
     * - absTol = 1e-9
     * - relativeTol = 1e-6
     * This approach provides stable comparisons for both small and large values.
     * @param f1 First scalar value.
     * @param f2 Second scalar value.
     * @return True if the values are considered approximately equal; false otherwise.
     */
    bool isCloseEnough(T f1, T f2) const;

    /**
     * @brief Joins another matrix with this matrix by appending its columns.
     * This method concatenates the given matrix to the right of the current matrix.
     * Both matrices must have the same number of rows. The current matrix is modified
     * in place by updating its internal row count, column count, and data storage.
     * @param matrix2 Matrix to be joined with the current matrix.
    * @return True if the matrices are compatible and the join succeeds; false otherwise.
     */
    bool join(const Matrix2<T>& matrix2);

    /**
     * @brief Swaps two rows of the matrix.
     * This method exchanges the rows at the specified indices in place. The contents of the matrix are modified directly.
     * @param index1 Index of the first row.
     * @param index2 Index of the second row.
     * @return True if both indices are valid and the rows are successfully swapped; false if either index is out of range.
     */
    bool swapRows(const int& index1, const int& index2);

    /**
     * @brief Performs a row operation by adding a scaled row to another row.
     * This method updates the matrix in place by multiplying the row at index2 by the given factor and adding the result to the row at index1:
     * row[index1] = row[index1] + mulFactor × row[index2]
     * This operation is commonly used in Gaussian and Gauss–Jordan elimination.
     * @param index1 Index of the target row to be updated.
     * @param index2 Index of the source row to be scaled and added.
     * @param mulFactor Scalar multiplier applied to the source row.
     * @return  True if both row indices are valid and the operation succeeds; false if either index is out of range.
     */
    bool mulAdd(int index1, int index2, T mulFactor);

    /**
     * @brief Solves a linear system using Gaussian elimination (vector-based interface).
     * This method is a convenience overload that accepts Vector<T> objects and
     * internally forwards the data to the core pointer-based linSolve implementation. The solution is written to the provided solution vector.
     * @param rhs Right-hand side vector.
     * @param size Size of the system (must match matrix dimensions).
     * @param solution Vector that will be updated with the computed solution.
     * @return True if the system is solved successfully; false if the system is singular or dimensions are incompatible.
     */
    bool linSolve(const Vector<T>& rhs, int size, Vector<T>& solution);

    /**
     * @brief Returns the transpose of a square matrix.
     * This method computes and returns the transpose of the current matrix, assuming it is square. It is intended as a specialized helper for algorithms that operate only on square matrices.
     * @return A new Matrix2<T> object representing the transposed square matrix.
     */
    Matrix2<T> transposeSquareMatrix() const;

    /**
     * @brief Multiplies all elements of a row by a scalar.
     * This method scales the row at the specified index by the given factor. The operation is performed in place and the current matrix is modified.
     * @param rowIndex Index of the row to be scaled.
     * @param mulFactor Scalar value by which the row elements are multiplied.
     * @return Reference to this matrix, allowing method chaining.
     */
    Matrix2<T>& multRow(int rowIndex, T mulFactor);

    /**
     * @brief Returns a submatrix formed by removing a specified row and column.
     * This method constructs a new matrix by excluding the given row and column from the current matrix. The original matrix remains unchanged.
     * This operation is commonly used in determinant and cofactor calculations.
     * @param row Index of the row to remove.
     * @param col Index of the column to remove.
     * @return A new Matrix2<T> object representing the resulting submatrix.
     */
    [[nodiscard]] Matrix2<T> getSubMatrix(int row, int col) const;
private:
    /**
     * @brief Constructs a matrix with the specified number of rows and columns, taking ownership of the input data.
     * This constructor sets the internal matrix data pointer to the provided `inputData`. The input pointer must point to an array of at least `nRows * nCols` elements.
     * After construction, the matrix takes full ownership of the data and will manage its deallocation.
     * @param nRows Number of rows of the matrix.
     * @param nCols Number of columns of the matrix.
     * @param inputData Pointer to an array of elements of type `T`. The matrix assumes ownership.
     * @note Do not delete or modify `inputData` after passing it to this constructor, as it is now managed by the matrix.
    */
    explicit Matrix2(int nRows, int nCols, T* inputData);

    /**
     * @brief Converts a 2D (row, column) index into a 1D linear index.
     * This method maps a given row and column index to the corresponding linear index in the internally stored row-major matrix data.
     * Bounds checking is performed on both row and column indices. If either index is out of range, this method throws `std::out_of_range`.
     * @param row Zero-based row index.
     * @param col Zero-based column index.
     * @return Linear index corresponding to (row, col) in row-major order.
     * @throws std::out_of_range If row or column index is outside valid bounds.
     */
    [[nodiscard]] int sub2Ind(int row, int col) const;

    /**
     * @brief Provides read-only access to a matrix element using a linear index.
     * This operator accesses the internal matrix storage using a zero-based linear index corresponding to the row-major layout.
     * Bounds checking is performed. If the index is out of range, this operator throws `std::out_of_range`.
     * @param linearIndex Zero-based linear index into the matrix data.
     * @return Constant reference to the requested matrix element.
     * @throws std::out_of_range If the index is outside the valid range[0, getTotalElements()).
     */
    const T& operator [] (const int& linearIndex) const;

    /**
     * @brief Provides mutable access to a matrix element using a linear index.
     * @param linearIndex Zero-based linear index into the matrix data.
     * @return Reference to the requested matrix element.
     * @throws std::out_of_range If the index is outside the valid range [0, getTotalElements()).
     */
    T& operator [] (const int& linearIndex);

    /**
     * @brief Allocates a contiguous block of memory for matrix storage.
     * This static utility function allocates memory for the specified number of elements of type `T` using dynamic allocation (`new[]`).
     * If memory allocation fails, the function catches `std::bad_alloc` and throws a `std::runtime_error` with an appropriate error message.
     * @param size Number of elements to allocate.
     * @return Pointer to the newly allocated memory block.
     * Pointer to the newly allocated memory block.
     */
    static T* allocateMemory(unsigned int size);

    /**
     * @brief Computes the column-wise mean of the input data matrix.
     * This method calculates the arithmetic mean of each column (feature) in the given input matrix.
     * The resulting vector contains one meanvalue per column, in the same order as the columns in the input data.
     * @param inputData The input data matrix for which column-wise means are computed.
     * @return A vector containing the mean of each column of the input matrix.
     */
    std::vector<T> computeColumnMeans(const Matrix2<T>& inputData);

    /**
     * @brief Centers the input data by subtracting column-wise means.
     * This method subtracts the precomputed mean of each feature (column)
     * from the corresponding column of the input data matrix. The operation
     * is performed in place, modifying the contents of inputData.
     * @param inputData Data matrix to be centered; updated in place.
     * @param columnMeans Vector containing the mean value for each column (feature).
     */
    void subtractColumnMeans(Matrix2<T>& inputData, const std::vector<T>& columnMeans);

    /**
     * @brief Computes the covariance matrix of the input data
     * This method computes the covariance matrix from the given input data
     * matrix. The input data is assumed to be centered (i.e., column means
     * have already been subtracted). Each column represents a feature and each row represents an observation.
     * @param inputData Centered data matrix used to compute the covariance matrix.
     * @return  The covariance matrix of the input data
     */
    Matrix2<T> computeCovariance(const Matrix2<T>& inputData);

    /**
     * @brief Computes eigenvectors of a covariance matrix using the inverse power iteration method.
     * This method computes the eigenvectors of the given covariance matrix by applying the inverse power iteration algorithm.
     * Note: Eigenvalues are stored in decreasing order, and the corresponding eigenvectors are computed accordingly and stored in the matrix.
     * For example, the first principal component corresponds to the largest eigenvalue, and the second principal component corresponds to the second-largest eigenvalue.
     * @param covarianceMatrix Symmetric covariance matrix for which eigenvectors are computed.
     * @param eigenVectors  Matrix that will be filled with the computed eigenvectors, stored column-wise.
     * @return  true if the eigenvector computation succeeds; false otherwise.
     */
    bool computeEigenVectors(const Matrix2<T>& covarianceMatrix, Matrix2<T>& eigenVectors);
private:
    T* m_matrixData = nullptr;
    int m_nRows, m_nCols, m_nElements;
};

template <class T>
Matrix2<T>::Matrix2() : m_nRows(1), m_nCols(1), m_nElements(1)
{
    m_matrixData = Matrix2<T>::allocateMemory(m_nElements);
    m_matrixData[0] = T();
}

template <class T>
Matrix2<T>::Matrix2(const int nRows, const int nCols) : m_nRows(nRows), m_nCols(nCols)
{
    m_nElements = m_nRows * m_nCols;
    m_matrixData = Matrix2<T>::allocateMemory(m_nElements);
    std::fill(m_matrixData, m_matrixData+m_nElements, T());
//    for(int i=0; i<m_nElements; i++)
//    {
//        m_matrixData[i] = 0.0;
//    }
}

template <class T>
Matrix2<T>::Matrix2(const int nRows, const int nCols, const T* inputData) : m_nRows(nRows), m_nCols(nCols)
{
    m_nElements = m_nRows * m_nCols;
    m_matrixData = Matrix2<T>::allocateMemory(m_nElements);
    std::copy(inputData, inputData+m_nElements, this->m_matrixData);
}

template <class T>
Matrix2<T>::Matrix2(const int nRows, const int nCols, T* inputData) : m_matrixData(inputData), m_nRows(nRows), m_nCols(nCols) , m_nElements(nRows * nCols)
{}

template <class T>
Matrix2<T>::Matrix2(const Matrix2<T>& rhs) : m_nRows(rhs.m_nRows), m_nCols(rhs.m_nCols), m_nElements(rhs.m_nElements)
{
    m_matrixData = Matrix2<T>::allocateMemory(m_nElements);
    std::copy(rhs.m_matrixData, rhs.m_matrixData+rhs.m_nElements, this->m_matrixData);
//    for(int i=0; i<m_nElements; i++)
//    {
//        m_matrixData[i] = rhs.m_matrixData[i];
//    }
}

template <class T>
Matrix2<T>::Matrix2(Matrix2<T>&& rhs) noexcept : m_matrixData(rhs.m_matrixData), m_nRows(rhs.m_nRows), m_nCols(rhs.m_nCols), m_nElements(rhs.m_nElements)
{
    rhs.m_matrixData = nullptr;
    rhs.m_nRows = 0;
    rhs.m_nCols = 0;
    rhs.m_nElements = 0;
}

template <class T>
Matrix2<T>& Matrix2<T>::operator=(const Matrix2<T>& rhs)
{
    if(this != &rhs)
    {
        this->m_nRows = rhs.m_nRows;
        this->m_nCols = rhs.m_nCols;
        this->m_nElements = rhs.m_nElements;
        delete [] this->m_matrixData;
        m_matrixData = Matrix2<T>::allocateMemory(this->m_nElements);
        std::copy(rhs.m_matrixData, rhs.m_matrixData+rhs.m_nElements, this->m_matrixData);
    }
    return *this;
}

template <class T>
Matrix2<T>& Matrix2<T>::operator=(Matrix2<T>&& rhs) noexcept
{
    // TODO: Replace with copy-and-swap for exception safety
    if(this != &rhs)
    {
        this->m_nRows = rhs.m_nRows;
        this->m_nCols = rhs.m_nCols;
        this->m_nElements = rhs.m_nElements;
        delete [] this->m_matrixData;
        this->m_matrixData = rhs.m_matrixData;
        rhs.m_matrixData = nullptr;
        rhs.m_nElements = 0;
        rhs.m_nRows = 0;
        rhs.m_nCols = 0;
    }
    return *this;
}

template <class T>
Matrix2<T>::~Matrix2() noexcept
{
    if(m_matrixData)
        delete [] m_matrixData;
    m_matrixData = nullptr;
}

template <class T>
T* Matrix2<T>::allocateMemory(const unsigned int size)
{
    T* ptr = nullptr;
    try
    {
        ptr = new T[size];
    }
    catch (const std::bad_alloc& msg)
    {
       throw std::runtime_error("Matrix2: failed to allocate memory!!");
    }
    return ptr;
}

template <class T>
bool Matrix2<T>::isRowMajor()
{
    return true;
}

template <class T>
bool Matrix2<T>::isColumnMajor()
{
    return false;
}

template <class T>
bool Matrix2<T>::resize(const int numRows, const int numCols)
{
    m_nRows = numRows;
    m_nCols = numCols;
    m_nElements = numRows * numCols;
    delete [] m_matrixData;
    try
    {
        m_matrixData = Matrix2<T>::allocateMemory(m_nElements);
        for(int i = 0; i < m_nElements; i++)
        {
            m_matrixData[i] = T(0);
        }
        //std::fill(m_matrixData, m_matrixData+m_nElements, T(0));
        return true;
    }
    catch(const std::runtime_error& msg)
    {
        std::cerr << msg.what() << "\n";
    }
    return false;
}

template <class T>
int Matrix2<T>::sub2Ind(const int row, const int col) const
{
    if( (row < m_nRows) && (row >=0) && (col < m_nCols) && (col >=0) )
        return (row * m_nCols) + col;
    throw std::out_of_range("Given row or col is out of range\n");
}

template <class T>
const T& Matrix2<T>::getElement(const int row, const int col) const
{
    int linearIndex = sub2Ind(row, col);
    return m_matrixData[linearIndex];
}

template <class T>
int Matrix2<T>::getTotalElements() const
{
    return m_nElements;
}

template <class T>
bool Matrix2<T>::setElement(const int row, const int col, T elementValue)
{
    try
    {
        int linearIndex = sub2Ind(row, col);
        m_matrixData[linearIndex] = elementValue;
        return true;
    }
    catch(const std::out_of_range& msg)
    {
        std::cout << msg.what() << "\n";
    }
    return false;
}

template <class T>
int Matrix2<T>::getNumRows() const
{
    return m_nRows;
}

template <class T>
int Matrix2<T>::getNumCols() const
{
    return m_nCols;
}

template <class T>
bool Matrix2<T>::operator==(const Matrix2<T>& rhs) const noexcept
{
    if( (this->m_nRows != rhs.m_nRows) || (this->m_nCols != rhs.m_nCols) )
        return false;

    for(int i=0; i<this->m_nElements; i++)
    {
        if( !isCloseEnough(this->m_matrixData[i] , rhs.m_matrixData[i]) )
            return false;
    }
    return true;
}

template <class T>
const T& Matrix2<T>::operator[] (const int& linearIndex) const
{
    if (linearIndex < 0 || linearIndex >= m_nElements)
        throw std::out_of_range("Given index is out of range");
    return m_matrixData[linearIndex];
}

template <class T>
T& Matrix2<T>::operator[] (const int& linearIndex)
{
    if (linearIndex < 0 || linearIndex >= m_nElements)
        throw std::out_of_range("Given index is out of range");
    return m_matrixData[linearIndex];
}

template <class U>
Matrix2<U> operator + (const Matrix2<U>& lhs, const Matrix2<U>& rhs)
{
    int numRows = lhs.m_nRows;
    int numCols = lhs.m_nCols;
    int numElements = lhs.m_nElements;
    U* tempData =  Matrix2<U>::allocateMemory(numElements);
    for(int i = 0; i < numElements; i++)
    {
        tempData[i] = lhs.m_matrixData[i] + rhs.m_matrixData[i];
    }
    Matrix2<U> result(numRows, numCols, tempData);
    tempData = nullptr; //Not required
    return result;
}

template <class U>
Matrix2<U> operator + (const U& lhs, const Matrix2<U>& rhs)
{
    int numRows = rhs.m_nRows;
    int numCols = rhs.m_nCols;
    int numElements = rhs.m_nElements;
    U* tempData =  Matrix2<U>::allocateMemory(numElements);
    for(int i = 0; i < numElements; i++)
    {
        tempData[i] = lhs + rhs.m_matrixData[i];
    }
    Matrix2<U> result(numRows, numCols, tempData);
    tempData = nullptr;
    return result;
}

template <class U>
Matrix2<U> operator + (const Matrix2<U>& lhs, const U& rhs)
{
    int numRows = lhs.m_nRows;
    int numCols = lhs.m_nCols;
    int numElements = lhs.m_nElements;
    U* tempData =  Matrix2<U>::allocateMemory(numElements);
    for(int i = 0; i < numElements; i++)
    {
        tempData[i] = lhs.m_matrixData[i] + rhs;
    }
    Matrix2<U> result(numRows, numCols, tempData);
    tempData = nullptr;
    return result;
}

template <class U>
Matrix2<U> operator - (const Matrix2<U>& lhs, const Matrix2<U>& rhs)
{
    int numRows = lhs.m_nRows;
    int numCols = lhs.m_nCols;
    int numElements = lhs.m_nElements;
    U* tempData =  Matrix2<U>::allocateMemory(numElements);
    for(int i = 0; i < numElements; i++)
    {
        tempData[i] = lhs.m_matrixData[i] - rhs.m_matrixData[i];
    }
    Matrix2<U> result(numRows, numCols, tempData);
    tempData = nullptr;
    return result;
}

template <class U>
Matrix2<U> operator - (const U& lhs, const Matrix2<U>& rhs)
{
    int numRows = rhs.m_nRows;
    int numCols = rhs.m_nCols;
    int numElements = rhs.m_nElements;
    U* tempData =  Matrix2<U>::allocateMemory(numElements);
    for(int i = 0; i < numElements; i++)
    {
        tempData[i] = lhs - rhs.m_matrixData[i];
    }
    Matrix2<U> result(numRows, numCols, tempData);
    tempData = nullptr;
    return result;
}

template <class U>
Matrix2<U> operator - (const Matrix2<U>& lhs, const U& rhs)
{
    int numRows = lhs.m_nRows;
    int numCols = lhs.m_nCols;
    int numElements = lhs.m_nElements;
    U* tempData =  Matrix2<U>::allocateMemory(numElements);
    for(int i = 0; i < numElements; i++)
    {
        tempData[i] = lhs.m_matrixData[i] - rhs;
    }
    Matrix2<U> result(numRows, numCols, tempData);
    tempData = nullptr;
    return result;
}

template <class U>
Matrix2<U> operator * (const Matrix2<U>& lhs, const Matrix2<U>& rhs)
{
    //std::cout << "lhs.m_nCols " << lhs.m_nCols << " " << "rhs.m_nRows " << rhs.m_nRows << "\n";
    if(lhs.m_nCols != rhs.m_nRows)
    {
        std::cerr << "Inner dimension should match, returning empty matrix2 \n";
        return Matrix2<U>();
    }

    int r_numRows = rhs.m_nRows;
    int r_numCols = rhs.m_nCols;
    int l_numRows = lhs.m_nRows;
    int l_numCols = lhs.m_nCols;

    // Size of the output matrix
    U* tempResult = Matrix2<U>::allocateMemory(lhs.m_nRows * rhs.m_nCols);

    // Loop through each row of the LHS
    for(int lhsRow = 0; lhsRow < l_numRows; lhsRow++)
    {
        // Loop through each column on the RHS
        for(int rhsCol = 0; rhsCol < r_numCols; rhsCol++)
        {
            U elementResult = 0.0;
            // Loop through each element of this LHS row
            for(int lhsCol = 0; lhsCol < l_numCols; lhsCol++)
            {
                // Compute the LHS linear index
                int lhsLinearIndex = (lhsRow * l_numCols) + lhsCol;

                // Compute the RHS linear index (based on LHS col)
                // rhs row number equal to lhs column number
                int rhsLinearIndex = (lhsCol * r_numCols) + rhsCol;

                // Perform the calculation on these elements
                elementResult += (lhs.m_matrixData[lhsLinearIndex] * rhs.m_matrixData[rhsLinearIndex]);
            }
            int resultLinearIndex = (lhsRow * r_numCols) + rhsCol;
            tempResult[resultLinearIndex] = elementResult;
        }
    }
    Matrix2<U> result(l_numRows, r_numCols, tempResult);
    tempResult = nullptr;
    return result;
}

template <class U>
Matrix2<U> operator * (const U& lhs, const Matrix2<U>& rhs)
{
    int numRows = rhs.m_nRows;
    int numCols = rhs.m_nCols;
    int numElements = rhs.m_nElements;
    U* tempData =  Matrix2<U>::allocateMemory(numElements);
    for(int i = 0; i <numElements; i++)
    {
        tempData[i] = lhs * rhs.m_matrixData[i];
    }
    Matrix2<U> result(numRows, numCols, tempData);
    tempData = nullptr;
    return result;
}

template <class U>
Matrix2<U> operator * (const Matrix2<U>& lhs, const U& rhs)
{
    int numRows = lhs.m_nRows;
    int numCols = lhs.m_nCols;
    int numElements = lhs.m_nElements;
    U* tempData =  Matrix2<U>::allocateMemory(numElements);
    for(int i = 0; i < numElements; i++)
    {
        tempData[i] = lhs.m_matrixData[i] * rhs;
    }
    Matrix2<U> result(numRows, numCols, tempData);
    tempData = nullptr;
    return result;
}

template <class U>
Vector<U> operator * (const Matrix2<U>& lhs, const Vector<U>& rhs)
{
    std::cout << "lhs.col " << lhs.m_nCols << " rhs.col " << rhs.getNumDims() << std::endl;
    if(lhs.m_nCols != rhs.getNumDims()) {

        std::cout << "lhs.col " << lhs.m_nCols << " rhs.col " << rhs.getNumDims() << std::endl;
        std::cout << lhs << std::endl;
        std::cout << "****************" << std::endl;
        std::cout << rhs << std::endl;
        throw std::invalid_argument("Number of columns in the matrix must equal number of rows in vector");
    }

    Vector<U> resultVec(lhs.m_nRows);
    for(int row = 0; row < lhs.m_nRows; row++)
    {
        U cumulativeSum = static_cast<U>(0.0);
        for(int col = 0; col < lhs.m_nCols; col++)
        {
            cumulativeSum += lhs.getElement(row, col) * rhs.getElement(col);
        }
        resultVec.setElement(row, cumulativeSum);
    }
    return resultVec;
}

template <class T>
bool Matrix2<T>::isSquare() const
{
    if(m_nRows == m_nCols)
        return true;
    return false;
}

template <class T>
bool Matrix2<T>::compare(const Matrix2<T>& matrix1, const double& tolerance) const
{
    if( (matrix1.m_nRows != this->m_nRows) || (matrix1.m_nCols != this->m_nCols) )
        throw std::invalid_argument("Attempt to compare two matrices with different dimension");

    // Loop over all the elements and compute the sum of squared distance.
    double cumulativeSum = 0.0;
    for(int i = 0; i < m_nElements; i++)
    {
        T element1 = matrix1.m_matrixData[i];
        T element2 = m_matrixData[i];
        cumulativeSum += ( (element1 - element2) * (element1 - element2) );
    }
    double finalValue = std::sqrt(cumulativeSum / ((matrix1.m_nRows * matrix1.m_nCols) - 1 ));
    if (finalValue < tolerance)
        return true;
    else
        return false;
}

template <class T>
bool Matrix2<T>::isCloseEnough(T f1, T f2) const
{
    const T absTol = static_cast<T>(1e-9);
    const T relativeTol = static_cast<T>(1e-6);
    return ( std::fabs(f1 - f2) <= std::max(absTol, relativeTol * std::max(std::fabs(f1), std::fabs(f2))) );
    //return std::fabs(f1 - f2) < 1e-9;
}

template <class T>
void Matrix2<T>::setToIdentity()
{
    if(!this->isSquare())
        throw std::runtime_error("The matrix is not a square ");

    for(int row = 0; row < m_nRows; row++)
    {
        for(int col = 0; col < m_nCols; col++)
        {
            int index = sub2Ind(row, col);
            if(row==col)
            {
                m_matrixData[index] = T(1.0);
            }
            else
            {
                m_matrixData[index] = T(0);
            }
        }
    }
}

template <class T>
bool Matrix2<T>::join(const Matrix2<T>& matrix2)
{
    if(m_nRows != matrix2.m_nRows)
        throw std::invalid_argument("Attempt to join two matrices with different number of rows is invalid");

    const int numRows1 = m_nRows;
    const int numCols1 = m_nCols;
    //int numRowsRhs = matrix2.m_nRows;
    const int numColsRhs = matrix2.m_nCols;
    const int totalCol = numCols1+numColsRhs;
    T* resultTemp = allocateMemory((numRows1 * totalCol));

    // Copy the two matrices into the new one.
    for(int row = 0; row < numRows1; row++)
    {
        for(int col = 0; col < totalCol; col++)
        {
            int linearIndex = (row * totalCol) + col;
            //std::cout << "linear index "  << linearIndex << "\n";
            //if(linearIndex < ( numCols1 + (row * totalCol) ) )
            if (col < numCols1)
            {
                int matLinearIndex1 = (row * numCols1) + col;
                //std::cout << "matLinearIndex1 "  << matLinearIndex1 << "\n";
                resultTemp[linearIndex] = m_matrixData[matLinearIndex1];
            }
            else
            {
                int linearIndex2 = (row * numColsRhs) + (col-numCols1);
                //std::cout << "totalCol " << totalCol << " " << "col " << col << std::endl;
                //std::cout << "linearIndex2 "  << linearIndex2 << "\n";
                resultTemp[linearIndex] = matrix2.m_matrixData[linearIndex2];
            }
        }
    }

    // Exceptional safety.
    const T* old = m_matrixData;
    m_matrixData = resultTemp;
    delete [] old;

    m_nRows = numRows1;
    m_nCols = totalCol;
    m_nElements = (m_nRows * m_nCols);

    resultTemp = nullptr; // Not needed.
    return true;
}

// Separate the matrix into two parts, around the column number provided
// Note: that the output is returned into two Matrix2<T> reference in the input argument list.
template <class T>
bool Matrix2<T>::separate(Matrix2<T>& matrix1, Matrix2<T>& matrix2, const int& colNum)
{
    if(&matrix1 == this || &matrix2 == this)
        throw std::invalid_argument("Cannot separate matrix into itself");

    if(colNum < 1 || colNum >= m_nCols)
        throw std::invalid_argument("Attempt to separate the matrix with invalid column number");

    const int globalRows = m_nRows;
    const int firstMatCol = colNum;
    const int secondMatCol = m_nCols - colNum;

    matrix1.resize(globalRows, firstMatCol);
    matrix2.resize(globalRows, secondMatCol);

    for(int row = 0; row < m_nRows; row++)
    {
        for(int col = 0; col < m_nCols; col++)
        {
            //int linearIndex = (row * m_nCols ) + col;
            if(col < colNum)
            {
                int firstMatrixIndex = (row * firstMatCol) + col;
                matrix1[firstMatrixIndex] = this->getElement(row, col);
            }
            else
            {
                int secondMatrixIndex = (row * secondMatCol) + (col-colNum);
                matrix2[secondMatrixIndex] = this->getElement(row, col);
            }
        }
    }
    return true;
}

template <class T>
bool Matrix2<T>::swapRows(const int& index1, const int& index2)
{
    const int i = index1;
    const int j = index2;
    if( !( (i < m_nRows) && (i>=0) && (j < m_nRows) && (j>=0) ) )
        throw std::out_of_range("Given row index out of range");

    if(i==j)
        return false;

    T* row_i = m_matrixData + (i * m_nCols);
    T* row_j = m_matrixData + (j * m_nCols);

    std::swap_ranges(row_i, row_i+m_nCols , row_j);

//    T* tempRow = allocateMemory(m_nCols);
//    for(int col = 0; col < m_nCols; col++)
//    {
//        tempRow[col] = m_matrixData[sub2Ind(i, col)];
//    }
//    for(int col = 0; col < m_nCols; col++)
//    {
//        m_matrixData[sub2Ind(i, col)] = m_matrixData[sub2Ind(j, col)];
//        m_matrixData[sub2Ind(j, col)] = tempRow[col];
//    }
//    delete [] tempRow;
    return true;
}

// Function to add a multiple of row of index2 to row of index1  (in place).
template <class T>
bool Matrix2<T>::mulAdd(const int index1, const int index2, T mulFactor)
{
    static_assert(std::is_arithmetic_v<T>, "mulAdd requires T to be an arithmetic");
    const int i = index1;
    const int j = index2;
    if( !( (i < m_nRows) && (i>=0) && (j < m_nRows) && (j>=0) ) )
        throw std::out_of_range("Given row index out of range");

    if(i==j)
        return false;

    for(int k=0; k<m_nCols; k++)
    {
        m_matrixData[sub2Ind(index1, k)] += ( m_matrixData[sub2Ind(index2, k)] * mulFactor );
    }
    return true;
}

//Function to find the row with the maximum element at the given column.
template <class T>
int Matrix2<T>::findRowWithMaximumElement(const int colIndex, const int startingRow) const
{
    static_assert(std::is_arithmetic_v<T>, "findRowWithMaximumElement requires T to be an arithmetic");

    if( !( (startingRow < m_nRows) && (startingRow >= 0) && (colIndex < m_nCols) && (colIndex >= 0) ) )
        throw std::out_of_range("Row or column index out of range");

    T tempValue = m_matrixData[sub2Ind(startingRow, colIndex)];
    int candidateRow = startingRow;
    for(int row = startingRow+1; row < m_nRows; row++)
    {
        T val = m_matrixData[sub2Ind(row, colIndex)];
        if( std::fabs(val) > std::fabs(tempValue) )
        {
            candidateRow = row;
            tempValue = val;
        }
    }
    return candidateRow;
}

template <class T>
Matrix2<T>& Matrix2<T>::multRow(const int rowIndex, T mulFactor)
{
    static_assert(std::is_arithmetic<T>::value, "multRow requires T to be an arithmetic type");
    if(mulFactor == 0)
        throw std::runtime_error("Cannot multiply a row by zero");

    if( !( (rowIndex < m_nRows) && (rowIndex >= 0)  ) )
        throw std::out_of_range("Row index out of range");

    T* tempData = m_matrixData + (rowIndex * m_nCols);
    for(int col = 0; col < m_nCols; col++)
    {
        tempData[col] *= mulFactor;
    }
//    for(int col = 0; col < m_nCols; col++)
//    {
//        m_matrixData[sub2Ind(rowIndex, col)] = (m_matrixData[sub2Ind(rowIndex, col)] * mulFactor);
//    }
    return *this;
}

template<class T>
Matrix2<T> Matrix2<T>::transposeSquareMatrix() const
{
    Matrix2<T> result(*this);
    for(int row = 0; row < result.m_nRows; row++)
    {
        for(int col = row+1; col < result.m_nCols; col++)
        {
            int linearIndex1 = (row * result.m_nCols) + col;
            int linearIndex2 = (col * result.m_nCols) + row;
            std::swap(result.m_matrixData[linearIndex2], result.m_matrixData[linearIndex1]);
        }
    }
    return result;
}

template <class T>
Matrix2<T> Matrix2<T>::transpose() const
{
    if(isSquare())
        return transposeSquareMatrix();

    //T* tempData = Matrix2<T>::allocateMemory(m_nElements);
    Matrix2<T> result(m_nCols, m_nRows);
    unsigned count = 0;
    for(int i = 0; i<m_nCols; i++)
    {
        for(int j = 0; j<m_nRows; j++)
        {
            int index = (m_nCols*j) + i;
            result.m_matrixData[count++] = m_matrixData[index];
            //tempData[count++] = m_matrixData[index];
        }
    }
    // std::swap(m_nRows, m_nCols);
    // std::copy(tempData, tempData+m_nElements, m_matrixData);
    // delete [] tempData;
    return result;
}

template<class T>
bool Matrix2<T>::isSymmetric() const
{
    if(!isSquare())
        return false;
    Matrix2<T> inputT = transpose();
    if(*this == inputT)
        return true;
    return false;
}

template <class T>
bool Matrix2<T>::isNonZero() const
{
    for(int i = 0; i < m_nElements; i++)
    {
        if(!isCloseEnough( m_matrixData[i], 0.0))
            return true;
    }
    return false;
}

template<class T>
int Matrix2<T>::rank() const
{
    bool flag = false;
    Matrix2<T> matrix;
    std::tie(flag, matrix) = reducedRowEchelonForm();
    assert(flag && "Unable to reduce rows");
    int count = 0;
    for(int r = 0; r < matrix.m_nRows; r++)
    {
       T pivot = matrix.m_matrixData[matrix.sub2Ind(r, r)];
        // In RREF, pivot = 1 when row is nonzero
        if (!matrix.isCloseEnough(pivot, 0.0))
            count++;
    }
    return count;
}

template <class T>
bool Matrix2<T>::isRowEchelonForm() const
{
    int lastLeadCol = -1;
    for(int row = 0; row < m_nRows; row++)
    {
        int leadCol = -1;
        for(int col = 0; col < m_nCols; col++)
        {
            if (!isCloseEnough(m_matrixData[sub2Ind(row, col)] , 0.0) )
            {
                leadCol = col;
                break;
            }
        }
        if(leadCol == -1)
        {
            for(int rr = row+1; rr < m_nRows; rr++)
            {
                for(int cc = 0; cc < m_nCols; cc++)
                {
                    if(!isCloseEnough(m_matrixData[sub2Ind(rr, cc)], 0.0))
                    {
                        return false;
                    }
                }
            }
            return true;
        }

        if(leadCol <= lastLeadCol)
            return false;
        for(int rr = row+1; rr < m_nRows; rr++)
        {
            if(!isCloseEnough(m_matrixData[sub2Ind(rr, leadCol)], 0.0 ))
            {
                return false;
            }
        }
        lastLeadCol = leadCol;
    }
    return true;
}

template <class T>
std::pair<bool, Matrix2<T>> Matrix2<T>::rowEchelonForm() const
{
    Matrix2<T> matrix(*this);

    for(int row = 0; row < matrix.m_nRows; row++)
    {
        int cRow = row;
        int cCol = row;
        int maxIndex = matrix.findRowWithMaximumElement(cCol, cRow);
        if (maxIndex != cRow)
        {
            const bool isSwapped = matrix.swapRows(cRow, maxIndex);
            assert(isSwapped && "Unable to swap rows");
        }

        T pivot = matrix.m_matrixData[matrix.sub2Ind(cRow, cCol)];
        if(matrix.isCloseEnough(pivot, 0.0))
            continue;

        for(int j = cRow+1; j < matrix.m_nRows; j++)
        {
            int factorIndex = (j * matrix.m_nCols) + cRow;
            T mulFactor = matrix.m_matrixData[factorIndex] / matrix.m_matrixData[matrix.sub2Ind(cRow, cRow)];

            for(int k = 0; k < matrix.m_nCols; k++)
            {
                matrix.m_matrixData[matrix.sub2Ind(j, k)] -=
                        mulFactor * matrix.m_matrixData[matrix.sub2Ind(cRow, k)];
            }
        }
    }
    return {true, matrix};
}

template <class T>
std::pair<bool, Matrix2<T>> Matrix2<T>::reducedRowEchelonForm() const
{
    Matrix2<T> matrix(*this);
    for(int r = 0; r < matrix.m_nRows; ++r)
    {
        int pivotCol = r;
        int pivotRow = matrix.findRowWithMaximumElement(r, pivotCol);
        if(pivotRow != r)
        {
            matrix.swapRows(r, pivotRow);
        }
        T pivot = matrix.m_matrixData[matrix.sub2Ind(r, pivotCol)];

        if(std::abs(pivot) < std::numeric_limits<T>::epsilon())
            continue;

        // Row Normalization
        T scaleFactor = static_cast<T>(1.0) / pivot;
        matrix.multRow(r, scaleFactor);

        for(int r2 = 0; r2 < matrix.m_nRows; ++r2)
        {
            if (r2 == r) continue;
            T factor = matrix.m_matrixData[matrix.sub2Ind(r2, pivotCol)];

            if(std::abs(factor) < std::numeric_limits<T>::epsilon())
                continue;

            for(int col = 0; col < matrix.m_nCols; col++)
            {
                matrix.m_matrixData[matrix.sub2Ind(r2, col)] -= factor * matrix.m_matrixData[matrix.sub2Ind(r, col)];
            }
        }
    }
    return {true, matrix};
}

template<class T>
Matrix2<T> Matrix2<T>::getSubMatrix(const int row, const int col) const
{
    // Sub matrix is always one dimension lesser than the parent matrix.
    Matrix2<T> subMatrix(m_nRows-1, m_nCols-1);
    int count = 0;
    for(int i = 0; i < m_nRows; i++)
    {
        for(int j = 0; j < m_nCols; j++)
        {
            if((i != row) && (j != col))
            {
                int linearIndex = sub2Ind(i, j);
                subMatrix.m_matrixData[count++] = m_matrixData[linearIndex];
                //std::cout << "i " << i << " " << "j " << j << std::endl;
            }
        }
    }
    return subMatrix;
}

template <class T>
T Matrix2<T>::determinant() const
{
    // O(n!) - for learning only, use LU decomposition O(n³) for production
    if(!isSquare())
        throw std::invalid_argument("Matrix is not square");
    T det;
    if((m_nRows == 2) && (m_nCols == 2))
    {
        det = ( m_matrixData[0] * m_matrixData[3] ) - (m_matrixData[1] * m_matrixData[2]);
    }
    else
    {
        int sign = 1;
        T cumulative = 0;
        for(int i = 0; i < m_nCols; i++)
        {
            T a0i = this->m_matrixData[i];
            Matrix2<T> subMatrix = this->getSubMatrix(0,i);
            T minorDet = subMatrix.determinant();
            cumulative += (sign * a0i) * minorDet;
            sign *= -1;
        }
        det = cumulative;
    }
    return det;
}

template <class T>
std::pair<bool, Matrix2<T>> Matrix2<T>::inverse() const
{
    if (!isSquare())
        throw std::invalid_argument("Matrix is not a square matrix");

    if(determinant() == 0)
        throw std::runtime_error("Matrix is singular (determinant is zero)");

    Matrix2<T> leftHalf;
    Matrix2<T> rightHalf;

    Matrix2<T> result(*this);
    Matrix2<T> identityMatrix(m_nRows, m_nCols);
    identityMatrix.setToIdentity();
    int originalNumCols = m_nCols;
    result.join(identityMatrix);

    for (int diagIndex = 0; diagIndex < result.m_nRows; diagIndex++)
    {
        int cRow = diagIndex;
        int cCol = diagIndex;

        // PIVOTING (correct)
        int maxIndex = result.findRowWithMaximumElement(cCol, cRow);

        if (maxIndex != cRow)
        {
            bool isSwapped = result.swapRows(cRow, maxIndex);
            assert(isSwapped && "Unable to swap rows");
        }

        // NORMALIZE THE PIVOT ROW   (fixed)
        T pivot = result.m_matrixData[result.sub2Ind(cRow, cCol)];

        if (result.isCloseEnough(pivot, 0.0))
        {
            // Matrix is singular
            // std::cout << "result = " << std::endl;
            // std::cout << result << std::endl;
            return {false, result};
        }

        if (!result.isCloseEnough(pivot, 1.0))
        {
            T mulFactor = T(1) / pivot;
            result.multRow(cRow, mulFactor);
        }

        // ELIMINATE BELOW THE PIVOT (fixed logic)
        for (int rowIndex = cRow + 1; rowIndex < result.m_nRows; rowIndex++)
        {
            T value = result.m_matrixData[result.sub2Ind(rowIndex, cCol)];

            if (!result.isCloseEnough(value, 0.0))
            {
                // FIXED: previously divided by zero
                T correctionFactor = -value;
                result.mulAdd(rowIndex, cRow, correctionFactor);
            }
        }

        // ELIMINATE ABOVE THE PIVOT (fixed logic)
        for (int rowIndex = 0; rowIndex < cRow; rowIndex++)
        {
            T value = result.m_matrixData[result.sub2Ind(rowIndex, cCol)];
            if (!result.isCloseEnough(value, 0.0))
            {
                T correctionFactor = -value;
                result.mulAdd(rowIndex, cRow, correctionFactor);
            }
        }
    }

    // 5. SPLIT AND EXTRACT RIGHT HALF
    // Matrix2<T> leftHalf;
    // Matrix2<T> rightHalf;
    const double colMedian = (originalNumCols);
    result.separate(leftHalf, rightHalf, colMedian);
    bool flag = (leftHalf == identityMatrix);
    if(!flag)
    {
        return {false, result};
    }

    // Copy inverse back
    result.m_nCols = originalNumCols;
    result.m_nElements = m_nRows * m_nCols;
    delete[] result.m_matrixData;
    result.m_matrixData = Matrix2<T>::allocateMemory(result.m_nElements);

    for(int i = 0; i < result.m_nElements; i++)
    {
        result.m_matrixData[i] = rightHalf.m_matrixData[i];
    }
//    std::cout << leftHalf << "\n";
//    std::cout << rightHalf << "\n";
    return {true, result};
}

template <class T>
bool Matrix2<T>::linSolve(const Vector<T>& rhs, int size, Vector<T>& solution)
{
    std::vector<T> b;
    for(int i = 0; i < size; i++)
    {
        b.push_back(rhs.getElement(i));
    }
    std::vector<T> sol(size);
    const bool re = linSolve(b.data(), size, sol.data());
    solution = Vector<T>(size);
    for(int i = 0; i < size; i++)
    {
        solution.setElement(i, sol[i]);
    }
    return re;
}

template <class T>
bool Matrix2<T>::linSolve(const T* rhs, int size, T* solution)
{
    //Performs gauss elimination followed by back substitution.
    if(!isSquare())
        throw std::invalid_argument("Matrix must be square to have a unique solution");

    if(m_nRows != size)
        throw std::invalid_argument("Dimension mismatch: rhs vector size must equal number of rows");

    if (rank() < m_nRows)
        throw std::runtime_error("Matrix is rank-deficient: infinitely many solutions");

    Matrix2<T> matrixRhs(size, 1);
    for(int i=0; i<size; i++)
    {
        matrixRhs.m_matrixData[i] = rhs[i];
    }
    // copy constructor.
    Matrix2<T> matrix(*this);
    matrix.join(matrixRhs);

    for(int row = 0; row < matrix.m_nRows; row++)
    {
        int cRow = row;
        int cCol = row;
        int maxIndex = matrix.findRowWithMaximumElement(cRow, cCol);
        if (maxIndex != cRow)
        {
            const bool isSwapped = matrix.swapRows(cRow, maxIndex);
            assert(isSwapped && "Unable to swap rows");
        }

        T pivot = matrix.m_matrixData[matrix.sub2Ind(cRow, cCol)];
        if(std::abs(pivot) < std::numeric_limits<T>::epsilon())
            throw std::runtime_error("Matrix is singular");

        for(int j = cRow+1; j < matrix.m_nRows; j++)
        {
            int factorIndex = (j * matrix.m_nCols) + cRow;
            T mulFactor = matrix.m_matrixData[factorIndex] / matrix.m_matrixData[matrix.sub2Ind(cRow, cRow)];

            for(int k = 0; k < matrix.m_nCols; k++)
            {
                matrix.m_matrixData[matrix.sub2Ind(j, k)] -=
                        mulFactor * matrix.m_matrixData[matrix.sub2Ind(cRow, k)];
            }
        }
    }

    // Back Substitution
    for(int i = matrix.m_nRows-1; i >= 0; --i)
    {
        for(int j = matrix.m_nRows-1; j > i; --j)
        {
            matrix.m_matrixData[matrix.sub2Ind(i,matrix.m_nCols-1)]  =  matrix.m_matrixData[matrix.sub2Ind(i,matrix.m_nCols-1)] - ( matrix.m_matrixData[matrix.sub2Ind(i,j)] * solution[j]);
        }
        solution[i] = matrix.m_matrixData[matrix.sub2Ind(i,matrix.m_nCols-1)] / matrix.m_matrixData[matrix.sub2Ind(i, i)];
    }
    // for(int i=0; i<size; i++)
    // {
    //     std::cout << solution[i] << "\n";
    // }
    return true;
}

template <class T>
bool Matrix2<T>::decompositionQR(Matrix2<T>& Q, Matrix2<T>& R) const
{
    //The following is a previous implementation of mine. It had several bugs, which were fixed by using suggestions from ChatGPT.
    Matrix2<T> inputMatrix(*this);

    // Verify matrix is square
    if(!inputMatrix.isSquare())
        return false;

    int n = inputMatrix.getNumCols();

    // store Householder reflectors
    std::vector<Matrix2<T>> Plist;

    for(int j = 0; j < n - 1; j++)
    {
        // --- Extract vector a = column j, from row j..n-1 ---
        Vector<T> a(n - j);
        for(int i = j; i < n; i++)
        {
            a.setElement(i - j, inputMatrix.getElement(i, j));
        }

        // -------------------------------------------------------------
        // *** FIX 1: Correct Householder reflector construction ***
        // alpha = -sign(a[0]) * ||a||
        // u = a - alpha * e1
        // v = u / ||u||
        // -------------------------------------------------------------

        T norm_a = a.norm();
        if (norm_a < static_cast<T>(1e-12))
            continue; // Column already zero

        T sign = (a.getElement(0) >= 0 ? 1 : -1);   // *** FIX: correct sign logic ***
        T alpha = sign * norm_a;                    // *** FIX: α = sign * ||a|| ***
        Vector<T> e1(n - j);
        for(int k = 0; k < n - j; k++)
        {
            e1.setElement(k, static_cast<T>(0));
        }
        e1.setElement(0, static_cast<T>(1));

        Vector<T> u = a - (alpha * e1);             // *** FIX: correct u formula ***
        T norm_u = u.norm();
        if(norm_u < static_cast<T>(1e-12))
            continue;

        Vector<T> v = u.normalized();               // normalized Householder vector

        // Build Ptemp = I - 2 * v*v^T   (size (n-j)x(n-j))
        Matrix2<T> Ptemp(n - j, n - j);
        Ptemp.setToIdentity();

        // -------------------------------------------------------------
        // *** FIX 2: Correct computation of Ptemp ***
        // -------------------------------------------------------------
        for(int r = 0; r < n - j; r++)
        {
            for(int c = 0; c < n - j; c++)
            {
                T val = Ptemp.getElement(r,c) - static_cast<T>(2.0) * v.getElement(r) * v.getElement(c);
                Ptemp.setElement(r, c, val);
            }
        }

        // Embed Ptemp into full-size P
        Matrix2<T> P(n, n);
        P.setToIdentity();

        for(int r = j; r < n; r++)
        {
            for(int c = j; c < n; c++)
            {
                P.setElement(r, c, Ptemp.getElement(r - j, c - j));
            }
        }

        Plist.push_back(P);

        // -------------------------------------------------------------
        // *** FIX 3: Apply P from the LEFT: A = P * A ***
        // -------------------------------------------------------------
        inputMatrix = P * inputMatrix;
    }

    // -------------------------------------------------------------
    // *** FIX 4: R is now simply inputMatrix (upper triangular) ***
    // -------------------------------------------------------------
    R = inputMatrix;

    // -------------------------------------------------------------
    // *** FIX 5: Build Q = P0 * P1 * P2 * ... in correct order ***
    // No transpose! Householder matrices satisfy P^T = P.
    // -------------------------------------------------------------
    Q.setToIdentity();
    for(size_t k = 0; k < Plist.size(); k++)
    {
        Q = Q * Plist[k];     // *** FIX: correct Q accumulation order ***
    }
    return true;
}

template <class T>
bool Matrix2<T>::eigenValuesQR(std::vector<T>& eigenValues) const
{
    std::cout << "\033[32m" << "Note: The current QR decomposition based eigen value computation algorithm works perfectly well for symmetric matrices" << "\033[0m" << std::endl;
    Matrix2<T> inputMatrix(*this);
    if(!inputMatrix.isSquare())
    {
        std::cerr <<"\033[31m" <<"Given matrix is not square" << "\033[0m" << std::endl;
        return false;
    }

    // if(!inputMatrix.isSymmetric())
    // {
    //     std::cerr << "Matrix is not symmetric." << std::endl;
    //     return EIG_MATRIXNOTSYMMETRIC;
    // }

    int numRows = inputMatrix.getNumRows();
    Matrix2<T> identityMatrix(numRows, numRows);
    identityMatrix.setToIdentity();

    Matrix2<T> Q(numRows, numRows);
    Matrix2<T> R(numRows, numRows);

    int maxIter = 1000;
    int iterationCount = 0;
    bool continueFlag = true;

    while((iterationCount < maxIter) && (continueFlag))
    {
        int statusQE = inputMatrix.decompositionQR(Q, R);
        inputMatrix = R * Q;

        if(inputMatrix.isRowEchelonForm())
            continueFlag = false;
        iterationCount++;
    }
    //std::cout << inputMatrix << std::endl;
    for(int i = 0; i < numRows; i++)
    {
        eigenValues.push_back(inputMatrix.getElement(i, i));
    }
    if(iterationCount == maxIter)
    {
        std::cout << "\033[31m" <<"Maximum number of iterations: " << "\033[0m" << "\033[32m" << maxIter << "\033[0m"  << "\033[31m" <<" exceeded while computing eigenvalues using QR decomposition." << "\033[0m" << std::endl;
        return true;
    }
    return true;
}

template <class T>
bool Matrix2<T>::inversePowerIteration(const T& eigenValue, Vector<T>& eigenVector) const
{
    Matrix2<T> inputMatrix(*this);
    if(!inputMatrix.isSquare())
        return false;
    // Make a copy of the input matrix.

    // Verify that the input matrix is square.
    if (!inputMatrix.isSquare())
        return false;

    // Setup a random number generator.
    std::random_device myRandomDevice;
    std::mt19937 myRandomGenerator(myRandomDevice());
    std::uniform_int_distribution<int> myDistribution(1.0, 10.0);

    /* The number of eigenvectors and eigenvalues that we will compute will be
        equal to the number of rows in the input matrix. */
    int numRows = inputMatrix.getNumRows();

    // Create an identity matrix of the same dimensions.
    Matrix2<T> identityMatrix(numRows, numRows);
    identityMatrix.setToIdentity();

    // Create an initial vector, v.
    Vector<T> v(numRows);
    for(int i = 0; i < numRows; ++i)
    {
        v.setElement(i, static_cast<T>(myDistribution(myRandomGenerator)));
    }

    // Iterate.
    int maxIterations = 100;
    int iterationCount = 0;
    T deltaThreshold = static_cast<T>(1e-9);
    T delta = static_cast<T>(1e6);
    Vector<T> prevVector(numRows);
    Matrix2<T> tempMatrix(numRows, numRows);

    while((iterationCount < maxIterations) && (delta > deltaThreshold))
    {
        // Store a copy of the current working vector to use for computing delta.
        prevVector = v;

        // Compute the next value of v.
        // (A-UI) w = v;
        // A --> Input matrix, U--> eigen value, I ---> Identity matrix
        tempMatrix = inputMatrix - (eigenValue * identityMatrix);
        Vector<T> w;
        tempMatrix.linSolve(v, v.getNumDims(), w);
        // bool flag;
        // Matrix2<T> tempInverse;
        // std::tie(flag, tempInverse) = tempMatrix.inverse();
        // assert(flag && "Inverse PI failed due to singular matrixx");
        // v = tempInverse * v;
        v = w;
        v = v.normalized();

        // Compute delta.
        delta = (v - prevVector).norm();

        // Increment iteration count.
        iterationCount++;
    }

    // Return the estimated eigenvector.
    eigenVector = v;

    // Set the return status accordingly.
    if(iterationCount == maxIterations)
    {
        std::cout << "\033[31m" <<"Maximum number of iterations: " << "\033[0m" << "\033[32m" << maxIterations << "\033[0m"  << "\033[31m" <<" exceeded while computing eigen vector using inverse power iteration method." << "\033[0m" << std::endl;
        return true;
    }
    return true;
}

template<class T>
bool Matrix2<T>::decompositionLU(Matrix2<T>& L, Matrix2<T>& U) const
{
    // Doolittle LU Implementation.
    if(!isSquare())
        throw std::invalid_argument("LU decomposition requires square matrix");

    Matrix2<T> lower(m_nRows, m_nCols);
    Matrix2<T> upper(m_nRows, m_nCols);
    lower.setToIdentity();

    const int n_dim = m_nRows;

    for(int k = 0; k < n_dim; k++)
    {
        // Upper Triangle matrix computation
        for(int j = k; j < n_dim; j++)
        {
            T productSum = static_cast<T>(0);
            for(int i = 0; i < k; i++)
            {
                productSum += lower.getElement(k, i) * upper.getElement(i, j);
            }
            T val = this->m_matrixData[sub2Ind(k, j)] - productSum;
            upper.setElement(k, j, val);
        }

        if(std::abs(upper.getElement(k,k)) < std::numeric_limits<T>::epsilon())
            throw std::runtime_error("Zero pivot");

        // Lower Triangle matrix computation
        for(int j = k+1; j < n_dim; j++)
        {
            T productSum = static_cast<T>(0);
            for(int i = 0; i < k; i++)
            {
                productSum += lower.getElement(j, i) * upper.getElement(i, k);
            }
            T val = (static_cast<T>(1))/upper.getElement(k, k) * (this->m_matrixData[sub2Ind(j, k)] - productSum);
            lower.setElement(j, k, val);
        }
    }

    Matrix2<T> result = lower * upper;
    // small verification.
    if(result == *this)
    {
        L = lower;
        U = upper;
        return true;
    }
    return false;
}

template<class T>
std::vector<T> Matrix2<T>::computeColumnMeans(const Matrix2<T>& inputData)
{
    const int numRows = inputData.getNumRows();
    const int numCols = inputData.getNumCols();
    std::vector<T> output;
    for(int col = 0; col < numCols; col++)
    {
        T cumulativeSum = static_cast<T>(0.0);
        for(int row = 0; row < numRows; row++)
        {
            cumulativeSum += inputData.getElement(row, col);
        }
        output.push_back(cumulativeSum / static_cast<T>(numRows));
    }
    return output;
}

template<class T>
void Matrix2<T>::subtractColumnMeans(Matrix2<T>& inputData, const std::vector<T>& columnMeans)
{
    const int numRows = inputData.getNumRows();
    const int numCols = inputData.getNumCols();

    for(int col = 0; col < numCols; col++)
    {
        for(int row = 0; row < numRows; row++)
        {
            T val = inputData.getElement(row, col) - columnMeans.at(col);
            inputData.setElement(row, col, val);
        }
    }
}

template<class T>
Matrix2<T> Matrix2<T>::computeCovariance(const Matrix2<T>& inputData)
{
    /*
     * Compute the covariance matrix
     * Note that here we use X^TX rather than XX^T as is the usual case.
     * This is because we are requiring our data to be arranged with one
     * column (p) for each variable, with one row (k) for each observation.
     * If we compute XX^T, the result would be a [KxK] matrix. The covariance
     * matrix should be [p x p], so we need to transpose, hence the use of X^TX.
     */
    const int numRows = inputData.getNumRows();
    Matrix2<T> inputTranspose = inputData.transpose();
    Matrix2<T> covInput =  ( static_cast<T>(1.0) / static_cast<T>(numRows - 1) ) *  (inputTranspose * inputData);
    return covInput;
}

template<class T>
bool Matrix2<T>::computeEigenVectors(const Matrix2<T>& covarianceMatrix, Matrix2<T>& eigenVectors)
{
    if(!covarianceMatrix.isSquare())
        throw std::invalid_argument("Covariance matrix is not a square matrix");

    if(!covarianceMatrix.isSymmetric())
        throw std::invalid_argument("Covariance matrix is not symmetric");

    std::vector<T> eigenValues;
    bool flag = covarianceMatrix.eigenValuesQR(eigenValues);
    if(!flag)
    {
        std::cerr << "Unable to compute eigen values for the given covariance matrix." << std::endl;
        return false;
    }
    std::sort(eigenValues.begin(), eigenValues.end(), [&](const T& a, const T& b) {
        return a > b;
    } );

    Matrix2<T> eigenVectorMatrix(covarianceMatrix.getNumRows(), covarianceMatrix.getNumCols());

    assert(eigenValues.size() == covarianceMatrix.getNumRows() && "Number of eigenvalues must equal matrix dimension");
    for(int i = 0; i < eigenValues.size(); i++)
    {
        Vector<T> tempEigenVector;
        T eig = eigenValues.at(i);
        bool flag = covarianceMatrix.inversePowerIteration(eig, tempEigenVector);
        if(!flag)
        {
            std::cerr << "Unable to compute eigen vector using Inverse Power Iteration Method for the given eigen value: " << eig << std::endl;
            throw std::runtime_error("Eigen Vector computation failed");
        }
        for(int row = 0; row < covarianceMatrix.getNumRows(); row++)
        {
            eigenVectorMatrix.setElement(row, i, tempEigenVector.getElement(row));
        }
    }
    
    eigenVectors = eigenVectorMatrix;
    return true;
}

template<class T>
bool Matrix2<T>::computePCA(Matrix2<T>& components)
{
    Matrix2<T> inputMatrix(*this);

    // compute column mean
    std::vector<T> columnMean = computeColumnMeans(inputMatrix);

    // subtract column mean from data
    subtractColumnMeans(inputMatrix, columnMean);

    // compute the covariance matrix;
    Matrix2<T> covInputMatrix = computeCovariance(inputMatrix);
    //std::cout << "covx " << std::endl;
    //std::cout << covInputMatrix << std::endl;
    Matrix2<T> eigenVectors;
    bool flag = computeEigenVectors(covInputMatrix, eigenVectors);
    if(!flag)
    {
        std::cerr << "Eigen vector computation of covariance matrix failed" << std::endl;
        return false;
    }
    components = eigenVectors;
    return true;
}

template <class U>
std::ostream& operator << (std::ostream& out, const Matrix2<U>& rhs)
{
    for(int i = 0; i < rhs.m_nRows; i++)
    {
        for(int j = 0; j < rhs.m_nCols; j++)
        {
            int index = rhs.sub2Ind(i,j);
            out << rhs.m_matrixData[index] << " ";
        }
        out << "\n";
    }
    return out;
}

#endif

// old method
// template <class T>
// int  Matrix2<T>::decompositionQR(Matrix2<T>& Q, Matrix2<T>& R)
// {
//     Matrix2<T> inputMatrix(*this);
//
//     // Verify that the input matrix is square.
//     if(!inputMatrix.isSquare())
//         return QR_MATRIXNOTSQUARE;
//
//     int numCols = inputMatrix.getNumCols();
//
//     // create a vector to store the P matrices for each column
//     std::vector<Matrix2<T>> Plist;
//
//     for(int j=0; j<numCols-1; j++)
//     {
//         // create the a1 and b1 vectors
//         // a1 is the column vector from A
//         // b1 is the vector onto which we wish to reflect a1.
//         Vector<T> a1(numCols-j);
//         Vector<T> b1(numCols-j);
//         for(int i=j; i<numCols; i++)
//         {
//             a1.setElement(i-j, inputMatrix.getElement(i,  j));
//             b1.setElement(i-j, static_cast<T>(0.0));
//         }
//         b1.setElement(0, static_cast<T>(0.0));
//
//         // compute the norm of the a1 vector
//         T a1norm = a1.norm();
//
//         // compute the sign we will use
//         int sgn = -1;
//         if(a1.getElement(0) < static_cast<T>(0.0))
//             sgn = 1;
//         // compute the u vector
//         Vector<T> u = a1 - (sgn * a1norm * b1);
//         //compute the n-vector
//         Vector<T> n = u.normalized();
//
//         Matrix2<T> nMat(numCols-j, 1);
//         // convert n to a matrix so that we can transpose it
//         for(int i=0; i<numCols-j; i++)
//         {
//             nMat.setElement(i,0,n.getElement(i));
//         }
//         // Transpose nMat
//         Matrix2<T> nMatT = nMat.transpose();
//         // create an identity matrix of the appropriate size.
//         Matrix2<T> I(numCols-j, numCols-j);
//         I.setToIdentity();
//         // compute Ptemp
//         Matrix2<T> Ptemp = I - static_cast<T>(2.0) * nMat * nMatT;
//
//         // From the P matrix with the original dimension
//         Matrix2<T> P(numCols, numCols);
//         P.setToIdentity();
//         for(int row=j; row<numCols; row++)
//         {
//             for(int col=j; col<numCols; col++)
//             {
//                 P.setElement(row, col, Ptemp.getElement(row-j, col-j));
//             }
//         }
//         // store the result into the Plist vector.
//         Plist.push_back(P);
//         // apply this transformation matrix to inputMatrix and use this result
//         inputMatrix = P * inputMatrix;
//     }
//     // compute Q
//     Matrix2<T> Qmat = Plist.at(0);
//     for(int i=1; i<numCols-1; i++)
//     {
//         Qmat = Qmat * Plist.at(i).transpose();
//     }
//     Q = Qmat;
//
//     // compute R
//     int numElements = Plist.size();
//     Matrix2<T> Rmat = Plist.at(numElements-1);
//     for(int i=numElements-2; i>=0; --i)
//     {
//         Rmat = Rmat * Plist.at(i);
//     }
//     Rmat = Rmat * (*this);
//     R = Rmat;
//     return 1;
// }