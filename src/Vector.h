/**
 * @file Linear_Algebra/Vector.h
 * @author Aravindhkumar Samathur Kalimuthu
 * @date   2025-Dec-04
 */

#ifndef VECTOR_H
#define VECTOR_H
#include <iostream>
#include <vector>
#include <stdexcept>
#include <tuple>

template <class T>
class Vector
{
public:
    Vector();
    explicit Vector(const std::vector<T>& inputData);
    explicit Vector(int numDims);
    Vector(const std::initializer_list<T>& inputData);
    ~Vector();

    [[nodiscard]] int getNumDims() const;
    [[nodiscard]] const T& getElement(int index) const;
    void setElement(int index, T value);
    T* data();
    // Function to return length of the vector.
    T norm();

    // Returns a normalized copy of the vector
    Vector<T> normalized();

    //Normalized in place
    void normalizeInPlace();

    Vector<T> operator + (const Vector<T>& rhs) const;
    Vector<T> operator - (const Vector<T> &rhs) const;
    Vector<T> operator * (const T& rhs) const;

    bool operator == (const Vector<T>& rhs) const noexcept;
    template <class U> friend Vector<U> operator * (const U& lhs, const Vector<U>& rhs);

    static T dot(const Vector<T>& lhs, const Vector<T>& rhs);
    static Vector<T> crossProduct(const Vector<T>& lhs, const Vector<T>& rhs);
    template <class U> friend std::ostream& operator << (std::ostream& out, const Vector<U>& rhs);

private:
    const T& operator [] (int index) const;
    T& operator [] (int index);
private:
    std::vector<T> m_vectorData;
    int m_nDims;
};

template <class T>
Vector<T>::Vector()
{
    m_nDims = 0;
    m_vectorData = std::vector<T>();
}

template <class T>
Vector<T>::Vector(const std::vector<T>& inputData) : m_vectorData(inputData), m_nDims(inputData.size())
{}

template<class T>
Vector<T>::Vector(const int numDims)
{
    m_nDims = numDims;
    m_vectorData = std::vector<T>(numDims, static_cast<T>(0.0));
}

template<class T>
Vector<T>::Vector(const std::initializer_list<T>& inputData) : m_vectorData(inputData)
{
    m_nDims = inputData.size();
}

template<class T>
Vector<T>::~Vector()
{}

template<class T>
int Vector<T>::getNumDims() const
{
    return m_nDims;
}

template<class T>
const T& Vector<T>::getElement(const int index) const
{
    if(index < 0 || index >= m_vectorData.size())
        throw std::out_of_range("Index is out of range");
    return m_vectorData[index];
}

template <class T>
void Vector<T>::setElement(const int index, const T value)
{
    if(index < 0 || index >= m_vectorData.size())
        throw std::out_of_range("Index is out of range");
    m_vectorData[index] = value;
}

template<class T>
T *Vector<T>::data()
{
    return m_vectorData.data();
}


template <class T>
T Vector<T>::norm()
{
    T cumulativeSum = static_cast<T>(0.0);
    for(int i=0; i<m_nDims; i++)
    {
        cumulativeSum += ( m_vectorData.at(i) * m_vectorData.at(i) );
    }
    return std::sqrt(cumulativeSum);
}

template<class T>
Vector<T> Vector<T>::normalized()
{
    T vecNorm = this->norm();
    Vector<T> result(m_vectorData);
    return result * (static_cast<T>(1.0) / vecNorm );
}

template<class T>
void Vector<T>::normalizeInPlace()
{
    T vecNorm = this->norm();
    for(int i=0; i<m_nDims; i++)
    {
        T tempValue = m_vectorData.at(i) * (static_cast<T>(1.0) / vecNorm);
        m_vectorData.at(i) = tempValue;
    }
}

template <class T>
Vector<T> Vector<T>::operator + (const Vector<T>& rhs) const
{
    if(m_nDims != rhs.m_nDims)
        throw std::invalid_argument("Vector dimension do not match");

    std::vector<T> result(m_nDims);
    for(int i=0; i<m_nDims; i++)
    {
        result[i] = m_vectorData[i] + rhs.m_vectorData[i];
    }
    return Vector<T>(result);
}

template<class T>
Vector<T> Vector<T>::operator - (const Vector<T>& rhs) const
{
    if(m_nDims != rhs.m_nDims)
        throw std::invalid_argument("Vector dimension do not match");

    std::vector<T> result(m_nDims);
    for(int i=0; i<m_nDims; i++)
    {
        result[i] = m_vectorData[i] - rhs.m_vectorData[i];
    }
    return Vector<T>(result);
}

template<class T>
Vector<T> Vector<T>::operator * (const T& rhs) const
{
    std::vector<T> result(m_nDims);
    for(int i=0; i<m_nDims; i++)
    {
        result[i] = m_vectorData[i] * rhs;
    }
    return Vector<T>(result);
}

template <class U>
Vector<U> operator * (const U& lhs, const Vector<U>& rhs)
{
    std::vector<U> result(rhs.m_nDims);
    for(int i=0; i<rhs.getNumDims(); i++)
    {
        result[i] = lhs * rhs.m_vectorData[i];
    }

    return Vector<U>(result);
}

template <class T>
const T& Vector<T>::operator [] (const int index) const
{
    if(index < 0 || index >= m_vectorData.size())
        throw std::out_of_range("Index is out of range");
    return m_vectorData[index];
}

template<class T>
T& Vector<T>::operator [] (const int index)
{
    if(index < 0 || index >= m_vectorData.size())
        throw std::out_of_range("Index is out of range");
    return m_vectorData[index];
}

template<class T>
bool Vector<T>::operator==(const Vector<T> &rhs) const noexcept
{
    if(this->m_nDims != rhs.m_nDims)
        throw std::invalid_argument("Vector dimension do not match");
    for(int i=0; i<m_nDims; i++)
    {
        if(m_vectorData[i] != rhs.m_vectorData[i])
            return false;
    }
    return true;
}

template <class T>
T Vector<T>::dot(const Vector<T>& lhs, const Vector<T>& rhs)
{
    if(lhs.m_nDims != rhs.m_nDims)
        throw std::invalid_argument("Vector dimension miss match");

    T sum = 0;
    for(int i=0; i<lhs.m_nDims; i++)
    {
        sum += (lhs.m_vectorData[i] * rhs.m_vectorData[i]);
    }
    return sum;
}

template<class T>
Vector<T> Vector<T>::crossProduct(const Vector<T>& lhs, const Vector<T>& rhs)
{
    if(lhs.m_nDims != rhs.m_nDims)
        throw std::invalid_argument("Vector dimension miss match");

    if(lhs.m_nDims != 3)
        throw std::invalid_argument("The cross product is only computed for three dimensional vector");

    std::vector<T> resultData;
    resultData.push_back( (lhs.m_vectorData.at(1) * rhs.m_vectorData.at(2)) - (lhs.m_vectorData.at(2) * rhs.m_vectorData.at(1)) );
    resultData.push_back( -((lhs.m_vectorData.at(0) * rhs.m_vectorData.at(2)) - (lhs.m_vectorData.at(2) * rhs.m_vectorData.at(0))) );
    resultData.push_back( (lhs.m_vectorData.at(0) * rhs.m_vectorData.at(1)) - (lhs.m_vectorData.at(1) * rhs.m_vectorData.at(0)) );
    Vector<T> resultVector(resultData);
    return resultVector;
}

template <class T>
std::ostream& operator << (std::ostream& out, const Vector<T>& rhs)
{
    out << "[ ";
    for(int i=0; i<rhs.m_nDims-1; i++)
    {
        out << rhs.m_vectorData[i] << ", ";
    }
    out << rhs.m_vectorData.back();
    out << " ]";
    return out;
}

#endif //VECTOR_H