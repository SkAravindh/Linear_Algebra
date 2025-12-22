#include <iostream>
#include <vector>
#include <sstream>
#include <fstream>
#include "Matrix.h"

void linearSolve()
{
    std::cout << "\033[032m" << "Testing Linear Solver (Ax = b)"  << "\033[0m" << std::endl;
    const std::vector<double> A = {
            -3, -2, -2, -5, -3, -3,  1,
            -1,  5,  0,  4, -4,  5, -3,
            -3,  1,  5, -2, -2, -3, -2,
            5, -1,  2,  2, -5,  3, -1,
            -4, -2, -2,  4,  5, -3,  0,
            4,  4,  0,  1,  5,  3, -5,
            2,  0, -1, -1,  4, -2, -4
    };
    Matrix2<double> solveTest(7,7, A.data());
    const std::vector<double> b = {-59, 14, -36, 3, 9, 24, -25};
    double solution[7];
    std::cout << "*************************************************************" << std::endl;
    std::cout << "Solving 7x7 Matrix: " << std::endl;
    std::cout << "test Matrix = " << std::endl;
    std::cout << solveTest << std::endl;
    std::cout << "Right hand side vector(RHS): " << std::endl;
    for(const auto& val: b)
    {
        std::cout << val << " ";
    }
    std::cout << std::endl;
    // Solve Ax=B
    solveTest.linSolve(b.data(), b.size(), solution);
    std::cout << "Solution vector as follows: " << std::endl;
    for(int i=0; i<7; i++)
    {
        std::cout << solution[i] << " ";
    }
    std::cout << std::endl << std::endl;
}

template <typename T>
int normalEquationLSQ(const Matrix2<T>& Xin, const Vector<T>& yin, Vector<double>& result)
{
    constexpr int QBLSQ_NOINVERSE = -1;
    Matrix2<T> X = Xin;
    Vector<T> y = yin;

    // compute the transpose of X
    Matrix2<T> XT = X.transpose();

    // compute XXT
    Matrix2<T> XXT = XT * X;

    // compute the inverse of this
    bool flag = false;
    Matrix2<T> inverse;
    std::tie(flag, inverse) = XXT.inverse();
    if(!flag)
    {
        return QBLSQ_NOINVERSE;
    }

    // multiply the inverse by XT
    Matrix2<T> XXTXT = inverse * XT;
    result = XXTXT * y;
    return 1;
}

void testLeastSquare()
{
    std::cout <<"\033[032m" <<"Code to test linear least squares implementation " <<"\033[0m"<< std::endl;
    std::cout << "Testing matrix transpose " << std::endl;
    std::cout << std::endl;
    {
        const std::vector<double> simpleData = {1.0, 3.0, -1.0, 13.0, 4.0, -1.0, 1.0, 9.0, 2.0, 4.0, 3.0, -6.0};
        Matrix2<double> testMatrix(3,4, simpleData.data());

        std::cout << "Original Matrix: " << std::endl;
        std::cout << testMatrix << std::endl;

        Matrix2<double> testMatrixT = testMatrix.transpose();
        std::cout << "The transposed result: " << std::endl;
        std::cout << testMatrixT << std::endl;

        std::cout << std::endl;
        std::cout << "Verify the dimension. " << std::endl;
        std::cout << "Original (row, cols) = (" << testMatrix.getNumRows() << "," << testMatrix.getNumCols() << ")." << std::endl;
        std::cout << "Transposed (row, cols) = (" << testMatrixT.getNumRows() << "," << testMatrixT.getNumCols() << ")." << std::endl;

        std::cout << std::endl;
        std::cout << "******************************************************************" << std::endl;
        std::cout << std::endl;
        std::cout << "Testing linear least square " <<std::endl;

        {
            // Define our X matrix
            const std::vector<double> Xdata = {1.0, 1.0, 1.0, 2.0, 1.0, 3.0};
            const Matrix2<double> X(3,2,Xdata.data());

            const std::vector<double> Ydata = {2.0, 4.0, 4.0};
            const Vector<double> y(Ydata);

            std::cout << "Testing with X = " << std::endl;
            std::cout << X << std::endl;
            std::cout << "And y= " << std::endl;
            std::cout << y << std::endl;

            Vector<double> result;
            int test = normalEquationLSQ(X, y, result);

            std::cout << "Solution: " << std::endl;
            std::cout << result << std::endl;
        }
    }
    std::cout << std::endl;
}

void testLU()
{
    {
        std::cout <<"\033[32m" << "Test with a simple square matrix (LU Decomposition)" << "\033[0m" << std::endl;
        const std::vector<double> data1 = { 3, 0, 1, 6, 1, 1, -3, 1, 0};
        Matrix2<double> mat(3,3, data1.data());
        Matrix2<double> lower;
        Matrix2<double> upper;
        bool result = mat.decompositionLU(lower, upper);
        if(!result)
        {
            std::cerr << "LU decomposition failed for given matrix" << std::endl;
        }
        std::cout << "Lower = " << std::endl;
        std::cout << lower << std::endl;
        std::cout << "Upper = " << std::endl;
        std::cout << upper << std::endl;
    }
    std::cout << std::endl;
}

void testQR()
{
    std::cout << "****************************************" << std::endl;
    std::cout <<"\033[32m" <<"Testing QR decomposition code." << "\033[0m" << std::endl;
    std::cout << "****************************************" << std::endl;

    {
        std::cout << "Testing with simple 3x3 matrix: " << std::endl;
        const std::vector<double> simpleData = {0.5, 0.75, 0.5, 1.0, 0.5, 0.75, 0.25, 0.25, 0.25};
        Matrix2<double> testMatrix(3,3, simpleData.data());
        std::cout << testMatrix << std::endl;

        std::cout << "Computing QR decomposition " << std::endl;
        Matrix2<double> Q(3,3);
        Matrix2<double> R(3,3);
        int status = testMatrix.decompositionQR(Q, R);
        std::cout << "R = " << std::endl;
        std::cout << R << std::endl;
        std::cout << "Q = " << std::endl;
        std::cout << Q << std::endl;
        std::cout << "QR = " << std::endl;
        Matrix2<double> QR = Q * R;
        std::cout << QR << std::endl;
        std::cout << "******************************************" << std::endl;
    }
    std::cout << std::endl;
    {
        std::cout << "Testing with simple 5X5 matrix: " << std::endl;
        const std::vector<double> simpleData = {
                8.662634278, 2.344098116, 3.4141587900, 9.81995948, 9.81241457,
                4.809636983, 7.7431332596, 9.871217856, 7.10078301, 8.127838524,
                1.346824860, 1.3120774834, 9.607366488, 2.852679282, 8.087038227,
                7.556075051, 5.8011785285, 3.550189544, 3.7807047754, 7.934423413,
                2.866445996, 7.1254410615, 4.531417307, 4.2970921476, 2.512658500
            };
        Matrix2<double> testMatrix(5,5, simpleData.data());
        std::cout << testMatrix << std::endl;
        std::cout << "Computing QR decomposition " << std::endl;
        Matrix2<double> Q(5,5);
        Matrix2<double> R(5,5);
        int status = testMatrix.decompositionQR(Q, R);
        std::cout << "R = " << std::endl;
        std::cout << R << std::endl;
        std::cout << "Q = " << std::endl;
        std::cout << Q << std::endl;
        std::cout << "QR = " << std::endl;
        Matrix2<double> QR = Q * R;
        std::cout << QR << std::endl;
        std::cout << "******************************************" << std::endl;
    }
    std::cout << std::endl;
}

void testEigenValuesVectors()
{
    {
        std::cout <<"\033[32m" <<"Computing Eigenvalues and Their Corresponding Eigenvectors Using QR Decomposition and the Power Iteration Method" <<"\033[0m"<< std::endl;
        std::cout <<"Testing with a simple (non-symmetrix 3x3 matrix)" << std::endl;
        const std::vector<double> simpleData = {0.5, 0.75, 0.5, 1.0, 0.5, 0.75, 0.25, 0.25, 0.25};
        //const std::vector<double> simpleData = {6.0,5.5,-1.0,5.5,1.0,-2.0,-1.0,-2.0,-3.0};
        Matrix2<double> testMatrix(3, 3, simpleData.data());
        std::cout << testMatrix << std::endl;

        std::vector<double> eigenValues;
        int returnStatus = testMatrix.eigenValuesQR(eigenValues);

       //std::cout << "Estimated Eigenvalues are: "  << std::endl;
        std::vector<std::pair<double, Vector<double>>> eigenPairs;
        for(const auto& ev : eigenValues)
        {
            // compute corresponding eigen vectors
            std::cout << "\033[32m" <<"Computing eigen vector of corresponding eigen value: " << "\033[0m" << "\033[34m" << ev << "\033[0m" << std::endl;
            Vector<double> eigenVector;
            testMatrix.inversePowerIteration(ev, eigenVector);
            eigenPairs.push_back({ev, eigenVector});
        }
        std::cout << std::endl;
        std::cout << "**********************************************************************" << std::endl;
        std::cout << "\033[032m" << "Eigen pair are: " << "\033[0m" <<  std::endl;
        for(const auto& pair : eigenPairs)
        {
            std::cout << "Eigenvalue: " << pair.first << " " << "Eigen Vector: " << pair.second << std::endl;
        }
        std::cout << "**********************************************************************" << std::endl;
    }
    std::cout << std::endl;
    {
        std::cout <<"Testing with a simple (symmetrix 3x3 matrix)" << std::endl;
        const std::vector<double> simpleData = {6.0, 5.5, -1.0, 5.5, 1.0, -2.0, -1.0, -2.0, -3.0};
        Matrix2<double> testMatrix(3, 3, simpleData.data());
        std::cout << testMatrix << std::endl;

        std::vector<double> eigenValues;
        int returnStatus = testMatrix.eigenValuesQR(eigenValues);

        //std::cout << "Estimated Eige nvalues are: "  << std::endl;
        std::vector<std::pair<double, Vector<double>>> eigenPairs;
        for(const auto& ev : eigenValues)
        {
            // compute corresponding eigen vectors
            Vector<double> eigenVector;
            std::cout <<eigenVector.getNumDims() << std::endl;
            testMatrix.inversePowerIteration(ev, eigenVector);
            eigenPairs.push_back({ev, eigenVector});
        }
        std::cout << std::endl;
        std::cout << "**********************************************************************" << std::endl;
        std::cout <<"\033[032m" << "Eigen pairs are: " << "\033[0m" <<  std::endl;
        for(const auto& pair : eigenPairs)
        {
            std::cout << "Eigenvalue: " << pair.first << " " << "Eigen Vector: " << pair.second << std::endl;
        }
        std::cout << "**********************************************************************" << std::endl;
    }
    std::cout << std::endl;
}

void testDeterminant()
{
    {
        std::cout <<"\033[032m" << "Testing The Determinant of a Matrix" << "\033[0m" << std::endl;
        const std::vector<double> data = {1, 3, -1, 4, -1, 1, 2, 4, 3};
        Matrix2<double> testMatrix(3, 3, data.data());
        std::cout << "**********************************************************************" << std::endl;
        std::cout << "Determinant computation of (3x3) matrix " << std::endl;
        std::cout << "test Matrix = " << std::endl;
        std::cout << testMatrix << std::endl;
        std::cout << "Determinant: " << std::endl;
        std::cout <<  testMatrix.determinant() << std::endl;
    }
    std::cout << std::endl;
}

void testRank()
{
    {
        std::cout <<"\033[032m" << "Testing The Rank of a Matrix" << "\033[0m" << std::endl;
        const std::vector<double> data = {1, 3, -1, 4, -1, 1, 2, 4, 3};
        Matrix2<double> testMatrix(3, 3, data.data());
        std::cout << "**********************************************************************" << std::endl;
        std::cout << "Rank of 3x3 matrix"  << std::endl;
        std::cout << "test Matrix= " << std::endl;
        std::cout << testMatrix << std::endl;
        std::cout << "Rank is : " << testMatrix.rank() << std::endl;
    }
    std::cout << std::endl;

    {
        std::cout <<"\033[032m" << "Testing The Rank of a Matrix" << "\033[0m" << std::endl;
        const std::vector<double> data = {2, 1, 3, 4, 4, 2, 6, 8, 1, 0, 1, 2, 3, 1, 4, 6};
        Matrix2<double> testMatrix(4, 4, data.data());
        std::cout << "**********************************************************************" << std::endl;
        std::cout << "Rank of 4x4 matrix"  << std::endl;
        std::cout << "test Matrix= " << std::endl;
        std::cout << testMatrix << std::endl;
        std::cout << "Rank is : " << testMatrix.rank() << std::endl;
    }
    std::cout << std::endl;
}

void testInverse()
{
    {
        std::cout <<"\033[032m" << "Testing an Inverse of a Matrix" << "\033[0m" << std::endl;
        const std::vector<double> data =
            {
                4, 1, 0, 2, 1,
                0, 3, 2, 1, 0,
                1, 0, 5, 0, 1,
                2, 1, 0, 4, 0,
                0, 2, 1, 0, 6
            };
        Matrix2<double> testMatrix(5, 5, data.data());
        std::cout << "**********************************************************************" << std::endl;
        std::cout << "Inverse of 5x5 matrix"  << std::endl;
        std::cout << "test Matrix = " << std::endl;
        std::cout << testMatrix << std::endl;
        std::cout << "Inverse is : " << std::endl;

        bool flag = false;
        Matrix2<double> inverse;
        std::tie(flag, inverse) = testMatrix.inverse();
        if(!flag)
        {
            std::cerr << "Unable to perform inverse, returning.." << std::endl;
            return;
        }
        std::cout << inverse << "\n";
    }
    std::cout << std::endl;
}

void testReducedRowEchelonForm()
{
    {
        std::cout <<"\033[032m" << "Testing the RREF of a Matrix" << "\033[0m" << std::endl;
        const std::vector<double> data =
            {
                2, 1, -1, 3, 0, 1,
                4, 5, -3, 1, 2, 0,
                -2, 5, -2, 2, 1, 1,
                3, 1, 1, -1, 4, 2,
                1, 2, 3, 0, 1, 5,
                2, -1, 1, 4, 2, 3
        };
        Matrix2<double> testMatrix(6, 6, data.data());
        std::cout << "**********************************************************************" << std::endl;
        std::cout << "Reduced row echelon form 6x6 matrix" << std::endl;
        std::cout << "test Matrix = " << std::endl;
        std::cout << testMatrix << std::endl;
        bool flag = false;
        Matrix2<double> rref;
        std::tie(flag, rref) = testMatrix.reducedRowEchelonForm();
        if(!flag)
        {
            std::cerr << "Unable to perform reduced row echelon form, returning.." << std::endl;
            return;
        }
        std::cout << "Reduced row echelon form: " << "\n";
        std::cout << rref << "\n";
    }
    std::cout << std::endl;
}

void testPCA()
{
    std::cout << "**************************************************************" << std::endl;
    std::cout << "\033[032m" << "Testing principal component analysis code. " << "\033[0m" << std::endl;
    std::cout << "***************************************************************" << std::endl;

    {
        std::cout << "Testing with 100 observation of 3 variables " << std::endl;
        std::string rowData;
        std::string number;
        std::stringstream rowDataStream;
        std::vector<double> testData;
        int numRows = 0;
        int numCols = 0;
        std::ifstream inputFile("../../src/data/PCATestData.csv");
        if(inputFile.is_open())
        {
            std::cout << "file opened successfully" << std::endl;
            while(!inputFile.eof())
            {
                // read the next line
                getline(inputFile, rowData);

                // loop through and extract the individual numbers
                rowDataStream.clear();
                rowDataStream.str(rowData);

                if(numRows < 1)
                    numCols = 0;

                while(rowDataStream.good())
                {
                    getline(rowDataStream, number, ',');
                    testData.push_back(atof(number.c_str()));
                    if(numRows < 1)
                        numCols++;
                }
                numRows++;
            }
            // close the file.
            inputFile.close();
            // for some reason, the above reads one line too many
            numRows--;
            testData.pop_back();
            std::cout << "completed reading file.. " << std::endl;
            std::cout << "Read " << numRows << " observation of " << numCols << " variables" << std::endl;
            const std::vector<double> pcaData = testData;
            Matrix2<double> inputMat(numRows, numCols, pcaData.data());
            Matrix2<double> eigenVectors;
            inputMat.computePCA(eigenVectors);
            std::cout << "Eigen vectors: " << std::endl;
            std::cout << eigenVectors << std::endl;

            std::cout << std::endl;
            std::cout << "\033[032m" << "Testing dimensionality reduction. " << "\033[0m" << std::endl;
            std::cout << "Starting with inputData which has " << inputMat.getNumRows() << " rows and " << inputMat.getNumCols() << " columns" << std::endl;
            std::cout << std::endl;
            std::cout << "Using only the first two principal components: " << std::endl;
            Matrix2<double> selectedComp, part2;
            eigenVectors.separate(selectedComp, part2, 2);
            std::cout << "selectedComp = "<< std::endl;
            std::cout << selectedComp << std::endl;
            Matrix2<double> selectedCompTranspose = selectedComp.transpose();
            Matrix2<double> inputMatTranspose = inputMat.transpose();
            Matrix2<double> proj = selectedCompTranspose * inputMatTranspose;
            Matrix2<double> newInputMat = proj.transpose();
            std::cout << "Result has " << newInputMat.getNumRows() << " rows and " << newInputMat.getNumCols() << " columns" << std::endl;
        }
    }
}

void testIterators()
{
    std::cout << "\033[032m" << "Testing iterator." << "\033[0m" << std::endl;
    std::cout << "************************************************************" << std::endl;
    const std::vector<double> data1 = { 3, 0, 1, 6, 1, 1, -3, 1, 0};
    Matrix2<double> mat(3,3, data1.data());
    typedef Matrix2<double>::iterator iter;
    std::cout << "Given Matrix: " << std::endl;
    for(iter it = mat.begin(); it != mat.end(); ++it)
    {
        std::cout << *it << " ";
    }
    std::cout << std::endl;
}

void basicOperations()
{
    {
        std::cout <<"\033[032m" << "Testing a basic operations of an API" << "\033[0m" << std::endl;
        const double simpleData[12] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0,7.0,8.0,9.0,10.0,11.0,12.0};
        Matrix2<double> testMatrix(3,4, simpleData);
        std::cout << "*****************************************\n";
        std::cout << "3x4 matrix test (testMatrix)." << std::endl;
        std::cout << testMatrix << "\n";

        std::cout << std::endl << "**************************" << std::endl;
        std::cout << "Test element retrieval." << std::endl;
        std::cout << "Element (0,0) = " << testMatrix.getElement(0,0) << std::endl;
        std::cout << "Element (1,0) = " << testMatrix.getElement(1,0) << std::endl;
        std::cout << "Element (2,0) = " << testMatrix.getElement(2,0) << std::endl;
        std::cout << "Element (0,1) = " << testMatrix.getElement(0,1) << std::endl;
        std::cout << "Element (1,1) = " << testMatrix.getElement(1,1) << std::endl;
        std::cout << "Element (2,1) = " << testMatrix.getElement(2,1) << std::endl;
        std::cout << "Element (5,5) = " << testMatrix.getElement(5,5) << std::endl;

        std::cout << std::endl << "**********************************" << std::endl;
        std::cout << "Test matrix multiplication." << std::endl;
        const double simpleData2[12] = {1.0,2.0,3.0, 1.0,2.0,3.0, 1.0,2.0,3.0, 1.0,2.0,3.0};
        Matrix2<double> testMatrix2(4,3, simpleData2);
        std::cout << "4x3 matrix (testMatrix2)" << std::endl;
        std::cout << testMatrix2 << "\n";
        std::cout << "Multiplication (testMatrix * testMatrix2) result: " << std::endl;
        Matrix2<double> multTest1 = testMatrix * testMatrix2;
        std::cout << multTest1 << "\n";

        std::cout << std::endl << "************************************" << std::endl;
        std::cout << "testMatrix2 * testMatrix: " << std::endl;
        Matrix2<double> multTest2 = testMatrix2 * testMatrix;
        std::cout << multTest2 << "\n";

        std::cout << std::endl << "************************************************ " << std::endl;
        std::cout << "Test multiplication of column vector by matrix. " << std::endl;
        const double columnData[3] = {1.5,2.5,3.5};
        const double squareData[9] = {1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0};
        Matrix2<double> testColumn(3,1,columnData);
        Matrix2<double> squareMatrix(3,3,squareData);
        std::cout << "Column vector = " << std::endl;
        std::cout << testColumn << std::endl;
        std::cout << "Square matrix = " << std::endl;
        std::cout << squareMatrix << std::endl;
        std::cout << "Column vector * Square Matrix = " << std::endl;
        std::cout << (testColumn * squareMatrix) << std::endl;
        std::cout << "Square Matrix * Column vector = " << std::endl;
        std::cout << (squareMatrix * testColumn ) << std::endl;
        std::cout << "Square matrix + 1.0 = " << std::endl;
        Matrix2<double> squareMatrix2 = squareMatrix + 1.0;
        std::cout << squareMatrix2 << std::endl;
        std::cout << "(square matrix + 1.0 ) * column vector = " << std::endl;
        std::cout << squareMatrix2 * testColumn << std::endl;

        // Test equality operator
        std::cout << std::endl << "*************************************" << std::endl;
        std::cout << "Test equality operator." << std::endl;
        std::cout << "testMatrix == testMatrix2: " << (testMatrix == testMatrix2) << std::endl;
        std::cout << "testMatrix2 == testMatrix: " << (testMatrix2 == testMatrix) << std::endl;
        std::cout << "(Let testMatrix3 = testMatrix)" << std::endl;
        Matrix2<double> testMatrix3 = testMatrix;
        std::cout << "testMatrix == testMatrix3: " << (testMatrix == testMatrix3) << std::endl;
        std::cout << "testMatrix3 == testMatrix: " << (testMatrix3 == testMatrix) << std::endl;

        //*********************************************************************************
        // Test matrix addition by scalar
        std::cout << std::endl << "*************************************" << std::endl;
        std::cout << "Test addition by scalar" << std::endl;
        std::cout << "testMatrix + 2.0 = " << std::endl;
        std::cout << testMatrix + 2.0 << std::endl;
        std::cout << "2.0 + testMatrix = " << std::endl;
        std::cout << 2.0 + testMatrix << std::endl;

        //************************************************************************************
        // Test matrix subtraction by scalar
        std::cout << std::endl << "***********************************" << std::endl;
        std::cout << "Test subtraction by scalar" << std::endl;
        std::cout << "testMatrix - 2.0 = " << std::endl;
        std::cout << testMatrix - 2.0 << std::endl;
        std::cout << "2.0 - testMatrix = " << std::endl;
        std::cout << 2.0 - testMatrix << std::endl;

        //************************************************************************************
        // Test matrix multiplication by scalar
        std::cout << std::endl << "************************************" << std::endl;
        std::cout << "Test multiplication by scalar" << std::endl;
        std::cout << "testMatrix * 2.0 = " << std::endl;
        std::cout << testMatrix * 2.0 << std::endl;
        std::cout << "2.0 * testMatrix = " << std::endl;
        std::cout << 2.0 * testMatrix << std::endl;
    }
    std::cout << std::endl;
}

void runAllFunciton()
{
    testDeterminant();
    testRank();
    testInverse();
    testReducedRowEchelonForm();
    linearSolve();
    testLeastSquare();
    testLU();
    testQR();
    testEigenValuesVectors();
    testPCA();
    testIterators();
}

int main()
{
    std::cout <<"\033[032m"<<"Linear Algebra Implementation. Note: the matrix entries are stored in row-major order." << "\033[0m" << std::endl;
    runAllFunciton();
    return 0;
}
